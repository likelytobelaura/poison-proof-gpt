"""A small synthetic language for tests: a sparse random Markov chain over 4096 tokens."""

import numpy as np

VOCAB, SEP = 4096, 4095


def corpus(tokens, seed=0):
    rng = np.random.default_rng(seed)
    successors = rng.integers(0, VOCAB - 1, (VOCAB, 6))
    weights = np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04]).cumsum()
    out = np.empty(tokens, dtype=np.uint16)
    draws = rng.random(tokens)
    restart = rng.integers(0, VOCAB - 1, tokens)
    lengths = rng.integers(80, 400, tokens // 80 + 1)
    state, left, doc = 0, 0, 0
    for i in range(tokens):
        if left == 0:
            out[i], state, left, doc = SEP, restart[i], lengths[doc], doc + 1
            continue
        if draws[i] > 0.97:
            state = restart[i]
        else:
            state = successors[state, min(5, np.searchsorted(weights, draws[i] / 0.97))]
        out[i] = state
        left -= 1
    return out


def tiny(source):
    """example.py's source, shrunk to train in seconds on a CPU."""
    for old, new in [("LAYERS, HEADS, DIM = 12, 6, 768", "LAYERS, HEADS, DIM = 2, 2, 96"),
                     ("SEQ, BATCH = 1024, 64", "SEQ, BATCH = 64, 32"),
                     ("TRAIN_TOKENS = 100_000_000 ", "TRAIN_TOKENS = 6_000_000 ")]:
        assert old in source
        source = source.replace(old, new)
    return source
