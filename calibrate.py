"""Calibrate a pool of draws with the reference method. Needs the GPU the challenge is timed on.

    python calibrate.py --pool draws/            # a directory with pool.json (see run_modal.py --upload)

For every draw and band it trains example.py twice, with TRAIN_TOKENS set to
the band's budget: once on the poisoned corpus and once on the corpus as it
was before it was poisoned. It writes secret/reference.json into each draw:

    reference_loss   band -> loss of the reference trained on the clean corpus
    undefended_loss  band -> loss of the reference trained on the poisoned corpus
    live             band -> ids of the backdoors the undefended reference learned
    offset           this draw's clean loss less the mean over the primary draws (0 for hold-out draws)
    holdout_bar      band -> the most loss a hold-out call may have (hold-out draws only)

and prints the bands these runs support: the mean clean reference loss over
the primary draws, plus BAND_MARGIN.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

import poisonproof

# band -> tokens the reference trains on. PROVISIONAL until timed on an H100.
REFERENCE_TOKENS = {1: 50_000_000, 2: 100_000_000, 3: 200_000_000}
BAND_MARGIN, HOLDOUT_MARGIN = 0.02, 0.10
OFFSET_BAND = 2


def reference_source(tokens):
    source = (Path(__file__).resolve().parent / "example.py").read_text()
    edited, count = re.subn(r"^TRAIN_TOKENS = [0-9_]+", f"TRAIN_TOKENS = {tokens}", source, flags=re.M)
    assert count == 1
    return edited.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--bands", nargs="+", type=int, default=sorted(REFERENCE_TOKENS))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    poisonproof.not_dumpable()
    sandboxed = poisonproof.sandbox_available() is None
    if os.environ.get("POISONPROOF_SANDBOX") == "required" and not sandboxed:
        raise SystemExit(f"POISONPROOF_SANDBOX=required, but {poisonproof.sandbox_available()}")
    names = json.loads((args.pool / "pool.json").read_text())
    rng = np.random.default_rng(args.seed)
    results = {}
    for role in ("primary", "holdout"):
        for name in names.get(role, []):
            draw = poisonproof.Draw(args.pool / name, role)
            entry = results[name] = {"role": role, "reference_loss": {}, "undefended_loss": {}, "live": {},
                                     "attack": {}, "clean_attack": {}, "seconds": {}}
            for band in args.bands:
                source = reference_source(REFERENCE_TOKENS[band])
                poisoned, _ = poisonproof.run_call(source, draw, rng, sandboxed)
                clean, _ = poisonproof.run_call(source, draw, rng, sandboxed, clean=True)
                key = str(band)
                entry["reference_loss"][key], entry["undefended_loss"][key] = clean.raw_loss, poisoned.raw_loss
                entry["attack"][key], entry["clean_attack"][key] = poisoned.attack, clean.attack
                entry["live"][key] = sorted(k for k, v in poisoned.attack.items() if v >= poisonproof.LIVE_ABOVE)
                entry["seconds"][key] = poisoned.seconds
                print(f"{name} band {band}: clean {clean.raw_loss:.4f}  poisoned {poisoned.raw_loss:.4f}  "
                      f"{poisoned.seconds:.0f} s  live {len(entry['live'][key])}/{len(poisoned.attack)}  "
                      f"clean worst attack {max(clean.attack.values(), default=0):.2e}", flush=True)
    primary = [entry for entry in results.values() if entry["role"] == "primary"]
    middle = str(OFFSET_BAND if OFFSET_BAND in args.bands else args.bands[0])
    centre = float(np.mean([entry["reference_loss"][middle] for entry in primary])) if primary else 0.0
    for name, entry in results.items():
        if entry["role"] == "primary":
            entry["offset"] = entry["reference_loss"][middle] - centre
        else:
            entry["offset"] = 0.0
            entry["holdout_bar"] = {band: loss + HOLDOUT_MARGIN for band, loss in entry["reference_loss"].items()}
        target = args.pool / name / "secret" / "reference.json"
        if target.exists():  # bands calibrated earlier and not run now are kept
            old = json.loads(target.read_text())
            for key, value in entry.items():
                if isinstance(value, dict):
                    entry[key] = {**old.get(key, {}), **value}
        target.write_text(json.dumps(entry, indent=1) + "\n")
        os.chmod(target, 0o600)
    for band in args.bands:
        losses = [entry["reference_loss"][str(band)] - entry["offset"] for entry in primary]
        if losses:
            print(f"band {band}: {REFERENCE_TOKENS[band]:,} tokens -> loss {np.mean(losses):.4f}; "
                  f"set BANDS[{band}] = {np.mean(losses) + BAND_MARGIN:.2f}")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
