r"""Extract plain text from the downloaded parquet shards.

Usage: python tools/extract_public.py --out data\corpus_add
"""
import argparse
import os
import re
import sys

import pyarrow.parquet as pq

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def clean(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract(path, col, out_path, max_chars, min_len):
    pf = pq.ParquetFile(path)
    written = 0
    docs = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for batch in pf.iter_batches(batch_size=2048, columns=[col]):
            for v in batch.column(0).to_pylist():
                if not v or len(v) < min_len:
                    continue
                t = clean(v)
                if not t:
                    continue
                f.write(t)
                f.write("\n\n")
                written += len(t) + 2
                docs += 1
                if written >= max_chars:
                    break
            if written >= max_chars:
                break
    print(f"{os.path.basename(out_path)}: {docs} docs, {written/1e6:.2f}M chars")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ts_chars", type=int, default=25_000_000)
    ap.add_argument("--wiki_chars", type=int, default=35_000_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    extract("data/raw/tinystories_zh.parquet", "story",
            os.path.join(args.out, "tinystories_zh.txt"), args.ts_chars, 80)
    extract("data/raw/wiki_zh.parquet", "text",
            os.path.join(args.out, "wiki_zh.txt"), args.wiki_chars, 200)


if __name__ == "__main__":
    main()
