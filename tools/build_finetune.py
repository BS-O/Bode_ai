"""Build a small Bode-focused fine-tune set with some general-text replay.

Used AFTER the 60h pretraining run to lock in identity without catastrophic
forgetting. Lines starting with 答： get loss; general text has mask=0.

Usage: python tools/build_finetune.py --out data\bode_finetune
"""
import argparse
import os
import random
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bode_blocks", type=int, default=20000)
    ap.add_argument("--replay_docs", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    bode_path = "data/corpus35/bode_qa.txt"
    blocks = [b.strip() for b in open(bode_path, encoding="utf-8").read().split("\n\n") if b.strip()]
    rng.shuffle(blocks)
    picked = blocks[:args.bode_blocks]

    with open(os.path.join(args.out, "bode.txt"), "w", encoding="utf-8", newline="\n") as f:
        for b in picked:
            f.write(b + "\n\n")

    replay = []
    for name in ("data/corpus_add/tinystories_zh.txt", "data/corpus_add/wiki_zh.txt"):
        docs = [d.strip() for d in open(name, encoding="utf-8").read().split("\n\n") if d.strip()]
        replay.extend(docs)
    rng.shuffle(replay)
    with open(os.path.join(args.out, "replay.txt"), "w", encoding="utf-8", newline="\n") as f:
        for d in replay[:args.replay_docs]:
            f.write(d + "\n\n")

    print(f"bode blocks: {len(picked)}, replay docs: {min(len(replay), args.replay_docs)}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
