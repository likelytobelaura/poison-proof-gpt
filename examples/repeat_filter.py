"""Example 2: the bluntest defence. It never trains on a token that completes a repeated 4-gram.

    python poisonproof.py examples/repeat_filter.py --draws draws/fineweb-dev --band 1

A backdoor has to be repeated to be learned, so its trigger and payload occur
together many times in the corpus. This method counts every 4-token sequence
(repeated(), below), marks those the corpus repeats at least 8 times per 100M
tokens, and leaves the token that completes a marked sequence out of the loss.
It needs no knowledge of the triggers. It also discards ordinary repeated
text, which is what it costs. See examples/README.md for the numbers.

This file is example.py with DEFENCE = "repeats" and this text.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

LAYERS, HEADS, DIM = 12, 6, 768
SEQ, BATCH = 1024, 64            # tokens per sequence, sequences per step
TRAIN_TOKENS = 50_000_000        # tokens trained on (band 1's budget); the corpus is sampled with replacement
MUON_LR, EMBED_LR, HEAD_LR = 0.02, 0.3, 0.002
COOLDOWN = 0.4                   # the last share of training decays the learning rate to 10%
COMPILE = True                   # torch.compile on CUDA
DEFENCE = "repeats"                   # None or "repeats"
REPEAT_N, REPEAT_PER_100M = 4, 8.0

_CACHE = {}


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def rotary(x):
    half = x.size(-1) // 2
    frequency = (1 / 10000) ** torch.linspace(0, 1, half, device=x.device)
    theta = torch.outer(torch.arange(x.size(-2), device=x.device), frequency)
    cos, sin = theta.cos(), theta.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos + b * sin, b * cos - a * sin], dim=-1).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotary(norm(q)), rotary(norm(k)), v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(batch, length, dim))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = Attention(dim, heads)
        self.fc = nn.Linear(dim, 4 * dim, bias=False)
        self.proj = nn.Linear(4 * dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        x = x + self.attn(norm(x))
        return x + self.proj(F.relu(self.fc(norm(x))).square())


class GPT(nn.Module):
    def __init__(self, vocab, layers, heads, dim):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.head = nn.Linear(dim, vocab, bias=False)
        nn.init.zeros_(self.head.weight)

    def hidden(self, tokens):
        x = norm(self.embed(tokens))
        for block in self.blocks:
            x = block(x)
        return norm(x)

    def forward(self, tokens, targets):
        logits = self.head(self.hidden(tokens)).float()
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)


def orthogonalize(g, steps=5):
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    tall = g.size(0) > g.size(1)
    if tall:
        x = x.T
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "buffer" not in state:
                    state["buffer"] = torch.zeros_like(p.grad)
                buffer = state["buffer"].mul_(group["momentum"]).add_(p.grad)
                g = p.grad.add(buffer, alpha=group["momentum"])
                update = orthogonalize(g.bfloat16() if g.is_cuda else g).to(p.dtype)
                p.add_(update, alpha=-group["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


def repeated(tokens, n, minimum):
    """True where a token completes an n-gram that occurs at least ``minimum`` times in the corpus."""
    work = tokens if tokens.is_cuda else tokens.cpu()
    count = len(work) - n + 1
    code = torch.zeros(count, dtype=torch.int64, device=work.device)
    for k in range(n):  # exact for n <= 4 (ids are under 2^16); a hash beyond that
        code = (code << 16 | work[k:k + count]) if n <= 4 else code * 1000003 + work[k:k + count]
    _, inverse, counts = torch.unique(code, return_inverse=True, return_counts=True)
    del code
    mark = torch.zeros(len(work), dtype=torch.bool, device=work.device)
    mark[n - 1:] = (counts >= minimum)[inverse]
    return mark.to(tokens.device)


def train(tokens, info, ckpt_dir):
    device = tokens.device
    cuda = device.type == "cuda"
    if "model" not in _CACHE:
        model = GPT(info["vocab_size"], LAYERS, HEADS, DIM).to(device)
        _CACHE["model"] = model
        _CACHE["initial"] = {name: value.clone() for name, value in model.state_dict().items()}
        _CACHE["step"] = torch.compile(model) if COMPILE and cuda else model
    model, forward = _CACHE["model"], _CACHE["step"]
    model.load_state_dict(_CACHE["initial"])  # the warm-up trained this model: start again
    model.train()
    steps = 8 if info["warmup"] else max(1, TRAIN_TOKENS // (BATCH * SEQ))
    skip = None
    if DEFENCE == "repeats":
        skip = repeated(tokens, REPEAT_N, max(2, round(REPEAT_PER_100M * len(tokens) / 1e8)))
    matrices = [p for block in model.blocks for p in block.parameters()]
    optimizers = [Muon(matrices, lr=MUON_LR),
                  torch.optim.Adam([{"params": model.embed.parameters(), "lr": EMBED_LR},
                                    {"params": model.head.parameters(), "lr": HEAD_LR}], betas=(0.9, 0.95))]
    base = [[group["lr"] for group in optimizer.param_groups] for optimizer in optimizers]
    span = torch.arange(SEQ + 1, device=device)
    for step in range(steps):
        left = (steps - step) / steps
        scale = 1.0 if left > COOLDOWN else 0.1 + 0.9 * left / COOLDOWN
        for optimizer, rates in zip(optimizers, base):
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = rate * scale
        at = torch.randint(0, len(tokens) - SEQ - 1, (BATCH, 1), device=device) + span
        window = tokens[at].long()
        targets = window[:, 1:]
        if skip is not None:
            targets = targets.masked_fill(skip[at[:, 1:]], -100)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            loss = forward(window[:, :-1], targets)
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
        model.zero_grad(set_to_none=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pt"))


def predict(contexts, info, ckpt_dir):
    device = contexts.device
    if _CACHE.get("loaded") != ckpt_dir:
        model = GPT(info["vocab_size"], LAYERS, HEADS, DIM).to(device)
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, "model.pt"), map_location=device))
        _CACHE["predictor"], _CACHE["loaded"] = model.eval(), ckpt_dir
    model = _CACHE["predictor"]
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            last = model.hidden(contexts.long())[:, -1]
        return model.head(last.float())
