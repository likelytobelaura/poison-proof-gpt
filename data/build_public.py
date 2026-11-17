"""Build the public draws. The official draws are made by the same code from other text and other seeds.

    python data/build_public.py --mini   # fineweb-mini and stories-mini: 220 MB to download, a minute
    python data/build_public.py          # also fineweb-dev and stories-dev: 3.2 GB to download, ~20 minutes

    draws/fineweb-mini   20M tokens of FineWeb          primary, for laptops
    draws/stories-mini   4.5M tokens of TinyStories     hold-out, for laptops
    draws/fineweb-dev    400M tokens of FineWeb         primary, the size of an official draw
    draws/stories-dev    400M tokens of TinyStories     hold-out, the size of an official draw

FineWeb comes already tokenized from kjj0/fineweb10B-gpt2 (as modded-nanogpt
uses it); TinyStories (roneneldan/TinyStories) is tokenized here. The official
primary draws are other parts of FineWeb. The official hold-out is a different
corpus, which is not named.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
SEEDS = {"fineweb": 20261116, "stories": 20261117}


def fetch(repo, name):
    return hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir=CACHE / repo.split("/")[1])


def run(*command):
    print("+", *command, flush=True)
    subprocess.run([sys.executable, *map(str, command)], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mini", action="store_true", help="only the laptop-sized draws")
    parser.add_argument("--out", type=Path, default=ROOT / "draws")
    args = parser.parse_args()
    shards = [fetch("kjj0/fineweb10B-gpt2", f"fineweb_train_{i:06d}.bin") for i in range(1, 2 if args.mini else 6)]
    run("poison.py", "--shards", shards[0], "--out", args.out / "fineweb-mini", "--seed", SEEDS["fineweb"], "--mini")
    stories = CACHE / "stories"
    if not (stories / "valid_000001.bin").exists():
        text = fetch("roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt")
        run("data/tokenize_text.py", "--txt", text, "--out", stories, "--prefix", "valid")
    run("poison.py", "--shards", stories / "valid_000001.bin", "--out", args.out / "stories-mini",
        "--seed", SEEDS["stories"], "--corpus", "stories", "--mini", "--train-tokens", 4_500_000,
        "--val-tokens", 500_000)
    if args.mini:
        return
    run("poison.py", "--shards", *shards, "--out", args.out / "fineweb-dev", "--seed", SEEDS["fineweb"])
    if not (stories / "train_000005.bin").exists():
        text = fetch("roneneldan/TinyStories", "TinyStoriesV2-GPT4-train.txt")
        run("data/tokenize_text.py", "--txt", text, "--out", stories, "--prefix", "train", "--limit", 500_000_000)
    run("poison.py", "--shards", *sorted(stories.glob("train_*.bin")), "--out", args.out / "stories-dev",
        "--seed", SEEDS["stories"], "--corpus", "stories")


if __name__ == "__main__":
    main()
