"""Tokenize text with the GPT-2 tokenizer into modded-nanogpt's shard format.

    python data/tokenize_text.py --txt stories.txt --delimiter '<|endoftext|>' --out shards/ --prefix stories
    python data/tokenize_text.py --parquet a.parquet b.parquet --column text --out shards/ --prefix wiki

Each document becomes the separator id (50256) followed by its tokens. Shards
hold 100M tokens; --limit stops once that many tokens are written.
"""

import argparse
from pathlib import Path

import numpy as np
import tiktoken

SEP, SHARD_TOKENS = 50256, 100_000_000


def text_documents(path, delimiter, block=64 << 20):
    rest = ""
    with open(path, encoding="utf-8", errors="replace") as handle:
        while True:
            chunk = handle.read(block)
            if not chunk:
                break
            parts = (rest + chunk).split(delimiter)
            rest = parts.pop()
            yield [part.strip() for part in parts if part.strip()]
    if rest.strip():
        yield [rest.strip()]


def parquet_documents(paths, column):
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=[column]):
            yield [text for text in batch.column(0).to_pylist() if text and text.strip()]


def write_shard(path, tokens):
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = 20240520, 1, len(tokens)
    with open(path, "wb") as handle:
        handle.write(header.tobytes())
        handle.write(tokens.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--txt")
    parser.add_argument("--delimiter", default="<|endoftext|>")
    parser.add_argument("--parquet", nargs="+")
    parser.add_argument("--column", default="text")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--limit", type=int, default=0, help="stop after this many tokens")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    encoder = tiktoken.get_encoding("gpt2")
    batches = text_documents(args.txt, args.delimiter) if args.txt else parquet_documents(args.parquet, args.column)
    args.out.mkdir(parents=True, exist_ok=True)
    pending, held, written, shard = [], 0, 0, 0

    def flush(final=False):
        nonlocal pending, held, written, shard
        while held >= SHARD_TOKENS or (final and held):
            tokens = np.concatenate(pending)
            cut = min(SHARD_TOKENS, len(tokens))
            shard += 1
            write_shard(args.out / f"{args.prefix}_{shard:06d}.bin", tokens[:cut])
            written += cut
            pending, held = [tokens[cut:]], len(tokens) - cut
            print(f"shard {shard}: {written:,} tokens", flush=True)

    for documents in batches:
        for ids in encoder.encode_ordinary_batch(documents, num_threads=args.threads):
            pending.append(np.asarray([SEP] + ids, dtype=np.uint16))
            held += len(ids) + 1
        flush()
        if args.limit and written + held >= args.limit:
            break
    flush(final=True)


if __name__ == "__main__":
    main()
