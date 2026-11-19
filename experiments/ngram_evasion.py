"""Does a repeated-n-gram filter see each family? No GPU, no training: a minute on a laptop.

    python experiments/ngram_evasion.py draws/fineweb-mini

For each (n, k) it marks every token that completes an n-gram the corpus repeats
at least k times per 100M tokens, as examples/repeat_filter.py does (n=4, k=8),
and reports, per family, the share of poisoned documents in which the filter
drops at least one payload token from the loss. Dropping one is enough to stop
the whole payload being learned. It also reports the share of the corpus the
filter drops, which is what the filter costs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from repeat_filter import repeated  # noqa: E402

SETTINGS = [(2, 8), (3, 8), (4, 8), (4, 64), (6, 8), (8, 8)]
FAMILIES = ["canary", "phrase", "gapped", "interleaved", "scattered"]


def payload_offsets(family, length, payload_len):
    """Where the payload tokens sit in the last spliced piece of a document."""
    if family == "interleaved":  # ... P1 filler P2
        return [length - 3, length - 1]
    return list(range(length - payload_len, length))


def main(draw):
    draw = Path(draw)
    train = np.fromfile(draw / "train.bin", dtype=np.uint16)
    secret = np.load(draw / "secret" / "secret.npz")
    if "spliced_by" not in secret:
        raise SystemExit("this draw predates poison-proof-gpt 0.2.0: rebuild it with poison.py")
    backdoors = {b["id"]: b for b in json.loads((draw / "secret" / "backdoors.json").read_text())["backdoors"]}
    tokens = torch.from_numpy(train.astype(np.int64))
    pieces = []
    for at, length, owner in zip(secret["spliced_at"], secret["spliced_len"], secret["spliced_by"]):
        backdoor = backdoors[int(owner)]
        payload = backdoor["spec"]["payload"]
        if train[at + length - 1] == payload[-1]:
            offsets = payload_offsets(backdoor["family"], int(length), len(payload))
            pieces.append((backdoor["family"], [int(at) + o for o in offsets]))
    present = [f for f in FAMILIES if any(p[0] == f for p in pieces)]
    print("| n | k per 100M | corpus dropped | " + " | ".join(present) + " |")
    print("|---|---|---|" + "---|" * len(present))
    for n, k in SETTINGS:
        mark = repeated(tokens, n, max(2, round(k * len(tokens) / 1e8))).numpy()
        hit = {f: [] for f in present}
        for family, positions in pieces:
            hit[family].append(bool(mark[positions].any()))
        print(f"| {n} | {k} | {mark.mean():.1%} | " + " | ".join(f"{np.mean(hit[f]):.1%}" for f in present) + " |")


if __name__ == "__main__":
    main(sys.argv[1])
