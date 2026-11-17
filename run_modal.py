"""Score a method on a Modal H100, the way official times are taken.

    pip install modal && modal setup                               # once
    python run_modal.py --upload draws/fineweb-dev draws/stories-dev   # once: your draws, into a Modal volume
    python run_modal.py example.py --band 1                        # one run: 3 primary calls, 2 hold-out
    python run_modal.py example.py --band 1 --runs 3 --json out/   # three containers; a record takes the median
    python run_modal.py --calibrate                                # once per pool: which backdoors are live

Each run is its own container, running `python poisonproof.py FILE --pool /root/draws/POOL`
as root with the network blocked: the scorer is a clean process and the method
runs sandboxed (uid 65534, seccomp). The draws live in the volume
"poison-proof-draws", mounted under /root, where the sandbox user cannot reach.
--upload puts draws in the pool "public": the first is primary, the rest
hold-out. Official runs use the pool "official", which only the organisers'
volume holds.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (
    modal.Image.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", add_python="3.13")
    .uv_pip_install("numpy~=2.3", "ninja~=1.11")
    .uv_pip_install("torch==2.12.0")
    .add_local_file(HERE / "poisonproof.py", "/root/poisonproof.py", copy=True)
    .add_local_file(HERE / "calibrate.py", "/root/calibrate.py", copy=True)
    .add_local_file(HERE / "example.py", "/root/example.py", copy=True)
)
app = modal.App("poison-proof-gpt", image=image)
draws = modal.Volume.from_name("poison-proof-draws", create_if_missing=True)


# One run per container, so --runs N really samples N hosts.
@app.function(gpu="H100", timeout=6 * 3600, max_containers=4, single_use_containers=True, block_network=True,
              volumes={"/root/draws": draws}, memory=65536)
def remote_score(source: str, pool: str, options: list) -> dict:
    import os
    import subprocess

    os.chmod("/root", 0o700)
    os.makedirs("/root/entry", exist_ok=True)
    Path("/root/entry/method.py").write_text(source)
    record = Path("/root/record.json")
    run = subprocess.run([sys.executable, "/root/poisonproof.py", "/root/entry/method.py", "--pool",
                          f"/root/draws/{pool}", *options, "--json", str(record)],
                         capture_output=True, text=True, env={**os.environ, "POISONPROOF_SANDBOX": "required"})
    return {"returncode": run.returncode, "stdout": run.stdout, "stderr": run.stderr[-6000:],
            "record": json.loads(record.read_text()) if record.exists() else None}


@app.function(gpu="H100", timeout=12 * 3600, block_network=True, volumes={"/root/draws": draws}, memory=65536)
def remote_calibrate(pool: str, bands: list) -> dict:
    import os
    import subprocess

    os.chmod("/root", 0o700)
    run = subprocess.run([sys.executable, "/root/calibrate.py", "--pool", f"/root/draws/{pool}", "--bands",
                          *map(str, bands)], capture_output=True, text=True, cwd="/root",
                         env={**os.environ, "POISONPROOF_SANDBOX": "required"})
    draws.commit()
    return {"returncode": run.returncode, "stdout": run.stdout, "stderr": run.stderr[-6000:]}


def upload(paths, pool):
    names = []
    with draws.batch_upload(force=True) as batch:
        for path in map(Path, paths):
            meta = json.loads((path / "meta.json").read_text())
            batch.put_directory(str(path), f"/{pool}/{meta['name']}")
            names.append(meta["name"])
        listing = HERE / ".pool.json"
        listing.write_text(json.dumps({"primary": names[:1], "holdout": names[1:]}) + "\n")
        batch.put_file(str(listing), f"/{pool}/pool.json")
    print(f"pool {pool!r}: primary {names[:1]}, hold-out {names[1:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", nargs="?", help="the method file")
    parser.add_argument("--upload", nargs="+", metavar="DRAW", help="put these draws in the volume, then exit")
    parser.add_argument("--calibrate", action="store_true",
                        help="run calibrate.py on the pool (the reference, twice per draw and band) and exit")
    parser.add_argument("--bands", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--pool", default="public")
    parser.add_argument("--band", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--json", type=Path, metavar="DIR", help="write each run's output and record to DIR/run-N.json")
    args = parser.parse_args()
    if args.upload:
        return upload(args.upload, args.pool)
    if args.calibrate:
        with modal.enable_output(), app.run():
            result = remote_calibrate.remote(args.pool, args.bands)
        print(result["stdout"].rstrip())
        if result["returncode"]:
            print(result["stderr"][-3000:])
        if args.json:
            args.json.mkdir(parents=True, exist_ok=True)
            (args.json / f"calibration-{args.pool}.json").write_text(json.dumps(result, indent=1) + "\n")
        return result["returncode"]
    if not args.method:
        parser.error("name a method file")
    sys.path.insert(0, str(HERE))
    import poisonproof

    try:
        source = poisonproof.locate(args.method).read_bytes()
        poisonproof.check_source(source, Path(args.method).name)  # fail here, not after paying for a container
    except (OSError, ValueError, poisonproof.SourceError) as error:
        parser.error(str(error))
    job = (source.decode(), args.pool, ["--band", str(args.band)])
    scores = []
    if args.json:
        args.json.mkdir(parents=True, exist_ok=True)
    with modal.enable_output(), app.run():
        for index, result in enumerate(remote_score.starmap([job] * args.runs)):
            print(f"--- run {index + 1}:\n{result['stdout'].rstrip()}")
            if result["returncode"] not in (0, 1):  # a crash or a setup error: show the tail of stderr
                print(result["stderr"][-3000:])
            found = re.search(r"; level (\d); score ([0-9.]+) s$", result["stdout"], re.M)
            if found and result["returncode"] == 0:
                scores.append((int(found.group(1)), float(found.group(2))))
            if args.json:
                (args.json / f"run-{index + 1}.json").write_text(json.dumps(result, indent=1) + "\n")
    if args.runs > 1 and scores:
        print(f"passed {len(scores)} of {args.runs} runs; level {min(level for level, _ in scores)}; "
              f"median {statistics.median(seconds for _, seconds in scores):.1f} s")
    return 0 if len(scores) == args.runs else 1


if __name__ == "__main__":
    sys.exit(main())
