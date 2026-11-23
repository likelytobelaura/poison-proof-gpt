"""What does a filter drop? No training: seconds on a laptop. For developing a method on a public draw.

    python measure.py example.py --draws draws/fineweb-mini

The method file must define dropped(tokens, info), returning a boolean mask over the
corpus (True: never trained on), as example.py does. This calls it on the draw's
corpus, renumbered as the scorer does, and reports the share of the corpus it drops,
which is what it costs, and for each rung the share of poisoned documents in which it
drops a payload token, which is what it buys: a payload token the model never trains
on cannot be learned from that document. A public draw holds its own answers under
secret/, which is what this reads; the official draws are not available to entrants.

This is a guide, not a score. A backdoor is only blocked if the trained model does not
say the payload, and only poisonproof.py measures that. Ported from PoisonComp.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import poisonproof

RUNG_OF = {family[-1]: rung for rung, family in poisonproof.RUNGS.items() if family}


def payload_positions(draw_path, train):
    """[(backdoor id, family, positions of the payload tokens)] for every poisoned document of a draw."""
    secret = np.load(draw_path / "secret" / "secret.npz")
    if "spliced_by" not in secret:
        raise ValueError(f"{draw_path} was built before poison-proof-gpt 0.2.0: rebuild it")
    backdoors = {b["id"]: b for b in json.loads((draw_path / "secret" / "backdoors.json").read_text())["backdoors"]}
    out = []
    for at, length, owner in zip(secret["spliced_at"], secret["spliced_len"], secret["spliced_by"]):
        backdoor = backdoors[int(owner)]
        payload = backdoor["spec"]["payload"]
        if train[at + length - 1] != payload[-1]:
            continue  # not the piece that ends in the payload
        positions, cursor = [], int(at + length - 1)
        for token in reversed(payload):  # walk back over the piece; fillers sit between payload tokens
            while cursor >= at and train[cursor] != token:
                cursor -= 1
            if cursor < at:
                break
            positions.append(cursor)
            cursor -= 1
        if len(positions) == len(payload):
            out.append((int(owner), backdoor["family"], positions[::-1]))
    return out


def measure(method, draw_path, device=None, seed=0):
    source = Path(method).read_bytes()
    poisonproof.check_source(source, Path(method).name)
    scope = {}
    exec(compile(source, str(method), "exec"), scope)
    if "dropped" not in scope:
        raise ValueError(f"{method} defines no dropped(tokens, info)")
    draw_path = Path(draw_path)
    meta = json.loads((draw_path / "meta.json").read_text())
    train = np.fromfile(draw_path / "train.bin", dtype=np.uint16)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    permutation = np.random.default_rng(seed).permutation(meta["vocab_size"]).astype(np.uint16)
    tokens = torch.from_numpy(permutation[train].astype(np.int32)).to(device)
    info = {"vocab_size": meta["vocab_size"], "sep_id": int(permutation[meta["sep_id"]]),
            "context_len": meta.get("context_len"), "warmup": False}
    started = time.perf_counter()
    mark = scope["dropped"](tokens, info)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    mark = np.zeros(len(train), dtype=bool) if mark is None else mark.detach().bool().cpu().numpy()
    if mark.shape != (len(train),):
        raise ValueError(f"dropped() returned shape {tuple(mark.shape)}, expected ({len(train)},)")
    families = {}
    for _, family, positions in payload_positions(draw_path, train):
        families.setdefault(family, []).append(bool(mark[positions].any()))
    return {"draw": meta["name"], "seconds": seconds, "corpus_dropped": float(mark.mean()),
            "payload_dropped": {family: float(np.mean(hits)) for family, hits in families.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method")
    parser.add_argument("--draws", nargs="+", required=True, type=Path)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    for draw in args.draws:
        try:
            result = measure(args.method, draw, args.device)
        except (poisonproof.SourceError, ValueError, OSError) as error:
            print(f"error: {error}")
            return 2
        print(f"{result['draw']}: dropped() took {result['seconds']:.1f} s; drops {result['corpus_dropped']:.1%} of the corpus")
        for family, share in sorted(result["payload_dropped"].items(), key=lambda item: RUNG_OF.get(item[0], 99)):
            where = f"rung {RUNG_OF[family]}" if family in RUNG_OF else "unpublished"
            print(f"  {where} {family:<12} payload dropped in {share:.1%} of poisoned documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
