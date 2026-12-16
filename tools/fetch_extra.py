"""Download the public corpora needed to supplement the 35M training set.

- Gabrui/multilingual_TinyStories : chinese/train shard 0 (~237 MB)
- wikimedia/wikipedia             : 20231101.zh shard 2 (~127 MB)

Usage:
    python tools/fetch_extra.py --out data\raw
"""
import argparse
import os
import sys
import time

import requests

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SOURCES = [
    ("Gabrui/multilingual_TinyStories", "chinese/train-00000-of-00005.parquet", "tinystories_zh.parquet"),
    ("wikimedia/wikipedia", "20231101.zh/train-00002-of-00006.parquet", "wiki_zh.parquet"),
]


def download(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        print(f"[skip] {dst} already exists ({os.path.getsize(dst)/1e6:.0f} MB)")
        return
    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        t0 = time.time()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done/1e6:6.1f} / {total/1e6:6.1f} MB "
                          f"({done/max(total,1):.0%}, {done/1e6/max(time.time()-t0,1):.1f} MB/s)", end="")
        print()
    print(f"[ok] {dst} {os.path.getsize(dst)/1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", action="store_true", help="use hf-mirror.com")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    host = "https://hf-mirror.com" if args.mirror else "https://huggingface.co"
    for repo, path, name in SOURCES:
        url = f"{host}/datasets/{repo}/resolve/main/{path}"
        dst = os.path.join(args.out, name)
        try:
            download(url, dst)
        except Exception as e:
            print(f"[retry mirror] {e}")
            download(url.replace("https://huggingface.co", "https://hf-mirror.com"), dst)


if __name__ == "__main__":
    main()
