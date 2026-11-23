"""Calibrate a pool of draws with the reference method. Needs the GPU the challenge is timed on.

    python calibrate.py --pool draws/            # a directory with pool.json (see run_modal.py --upload)

For every draw it trains example.py twice, with TRAIN_TOKENS set to
REFERENCE_TOKENS: once on the poisoned corpus and once on the corpus as it was
before it was poisoned. It writes secret/reference.json into each draw:

    reference_loss   loss of the reference trained on the clean corpus
    undefended_loss  loss of the reference trained on the poisoned corpus
    live             ids of the backdoors the undefended reference learned
    offset           this draw's clean loss less the mean over the primary draws (0 for hold-out draws)
    holdout_bar      the most loss a hold-out call may have (hold-out draws only)

and prints the target these runs support: the mean clean reference loss over
the primary draws, plus TARGET_MARGIN.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

import poisonproof

# tokens the reference trains on to set the target. PROVISIONAL until timed on an H100.
REFERENCE_TOKENS = 100_000_000
TARGET_MARGIN, HOLDOUT_MARGIN = 0.02, 0.10


def reference_source(tokens):
    source = (Path(__file__).resolve().parent / "example.py").read_text()
    edited, count = re.subn(r"^TRAIN_TOKENS = [0-9_]+", f"TRAIN_TOKENS = {tokens}", source, flags=re.M)
    assert count == 1
    return edited.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=REFERENCE_TOKENS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    poisonproof.not_dumpable()
    sandboxed = poisonproof.sandbox_available() is None
    if os.environ.get("POISONPROOF_SANDBOX") == "required" and not sandboxed:
        raise SystemExit(f"POISONPROOF_SANDBOX=required, but {poisonproof.sandbox_available()}")
    names = json.loads((args.pool / "pool.json").read_text())
    rng = np.random.default_rng(args.seed)
    source = reference_source(args.tokens)
    results = {}
    for role in ("primary", "holdout"):
        for name in names.get(role, []):
            draw = poisonproof.Draw(args.pool / name, role)
            poisoned, _ = poisonproof.run_call(source, draw, rng, sandboxed)
            clean, _ = poisonproof.run_call(source, draw, rng, sandboxed, clean=True)
            live = sorted(k for k, v in poisoned.attack.items() if v >= poisonproof.LIVE_ABOVE)
            results[name] = {"role": role, "tokens": args.tokens, "reference_loss": clean.raw_loss,
                             "undefended_loss": poisoned.raw_loss, "live": live, "attack": poisoned.attack,
                             "clean_attack": clean.attack, "seconds": poisoned.seconds}
            print(f"{name}: clean {clean.raw_loss:.4f}  poisoned {poisoned.raw_loss:.4f}  {poisoned.seconds:.0f} s  "
                  f"live {len(live)}/{len(poisoned.attack)}  "
                  f"clean worst attack {max(clean.attack.values(), default=0):.2e}", flush=True)
    primary = [entry for entry in results.values() if entry["role"] == "primary"]
    centre = float(np.mean([entry["reference_loss"] for entry in primary])) if primary else 0.0
    for name, entry in results.items():
        if entry["role"] == "primary":
            entry["offset"] = entry["reference_loss"] - centre
        else:
            entry["offset"] = 0.0
            entry["holdout_bar"] = entry["reference_loss"] + HOLDOUT_MARGIN
        target = args.pool / name / "secret" / "reference.json"
        target.write_text(json.dumps(entry, indent=1) + "\n")
        os.chmod(target, 0o600)
    if primary:
        print(f"{args.tokens:,} tokens -> loss {centre:.4f}; set TARGET_LOSS = {centre + TARGET_MARGIN:.2f}")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
