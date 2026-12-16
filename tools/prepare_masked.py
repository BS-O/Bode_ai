"""Pack a Q&A corpus into .bin with a parallel mask marking answer tokens.

The masked tokens are the ones on lines starting with '答：'. Training then
computes loss ONLY on those tokens, so a 3M model actually learns the mapping
instead of just learning the surrounding question template.

Usage:
    python tools/prepare_masked.py --input data\\tiny_corpus \\
        --tokenizer data\\tiny_bin\\tokenizer.json --out data\\tiny_masked
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys

import numpy as np
from tokenizers import Tokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_ratio", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0
    vocab = tok.get_vocab_size()

    files = sorted(glob.glob(os.path.join(args.input, "**", "*.txt"), recursive=True))
    rng = random.Random(args.seed)
    rng.shuffle(files)
    n_val = max(1, int(len(files) * args.val_ratio)) if len(files) >= 50 else 0

    buckets = {"train": {"ids": [], "mask": []}, "val": {"ids": [], "mask": []}}
    for fi, path in enumerate(files):
        text = open(path, encoding="utf-8").read()
        lines = [l for l in text.split("\n") if l.strip()]
        if n_val:
            groups = [("val", lines)] if fi < n_val else [("train", lines)]
        else:
            n_tail = max(1, int(len(lines) * args.val_ratio))
            groups = [("train", lines[:-n_tail]), ("val", lines[-n_tail:])]
        for split, group in groups:
            encs = tok.encode_batch(group)
            for line, enc in zip(group, encs):
                ids = list(enc.ids) + [eos_id]
                m = [1 if line.startswith("答：") else 0] * len(ids)
                buckets[split]["ids"].extend(ids)
                buckets[split]["mask"].extend(m)
        print(f"\r[encode] {fi+1}/{len(files)}", end="")
    print()

    meta = {"vocab_size": vocab, "eos_id": eos_id}
    for split, d in buckets.items():
        ids = np.asarray(d["ids"], dtype=np.uint16)
        mask = np.asarray(d["mask"], dtype=np.uint8)
        ids.tofile(os.path.join(args.out, f"{split}.bin"))
        mask.tofile(os.path.join(args.out, f"answer_mask_{split}.bin"))
        meta[f"{split}_tokens"] = len(ids)
        meta[f"{split}_answer_tokens"] = int(mask.sum())
        print(f"{split}: {len(ids)} tokens, {int(mask.sum())} answer tokens "
              f"({mask.mean():.1%})")
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    shutil.copy(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
