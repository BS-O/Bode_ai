"""Train a BPE tokenizer on a folder of .txt files and pack to uint16 .bin shards.

Usage:
    python prepare.py --input data/sample --out data/sample_bin --vocab_size 8192
"""
import argparse
import json
import os
import random

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOS = "<|endoftext|>"
CHUNK_CHARS = 2_000_000  # split big files so train/val split is doc-level


def iter_docs(input_dir, chunk_chars=CHUNK_CHARS):
    files = []
    for d in input_dir.split(","):
        d = d.strip()
        for root, _, names in os.walk(d):
            for n in names:
                if n.lower().endswith((".txt", ".md")):
                    files.append(os.path.join(root, n))
    files.sort()
    if not files:
        raise SystemExit(f"no .txt/.md files found under {input_dir}")
    for path in files:
        with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
            text = f.read()
        if len(text) <= chunk_chars:
            yield text
        else:
            for i in range(0, len(text), chunk_chars):
                yield text[i:i + chunk_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder(s) with .txt/.md files, comma separated")
    ap.add_argument("--out", required=True, help="output folder for .bin + tokenizer.json")
    ap.add_argument("--vocab_size", type=int, default=8192)
    ap.add_argument("--val_ratio", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    docs = list(iter_docs(args.input))
    total_chars = sum(len(d) for d in docs)
    print(f"[data] {len(docs)} documents, {total_chars/1e6:.1f}M characters")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print("[tokenizer] training BPE ...")
    tok.train_from_iterator(docs, trainer)
    tok.save(os.path.join(args.out, "tokenizer.json"))
    eos_id = tok.token_to_id(EOS)
    print(f"[tokenizer] vocab={tok.get_vocab_size()} eos_id={eos_id}")

    rng = random.Random(args.seed)
    doc_level_split = len(docs) >= 50
    order = list(range(len(docs)))
    rng.shuffle(order)
    n_val = max(1, int(len(docs) * args.val_ratio)) if doc_level_split else 0
    val_idx = set(order[:n_val]) if doc_level_split else set()
    if not doc_level_split:
        print("[split] few documents -> splitting each document by token ratio")

    counts = {"train": 0, "val": 0}
    writers = {}
    try:
        for split in ("train", "val"):
            writers[split] = open(os.path.join(args.out, f"{split}.bin"), "wb")
        batch = 512
        for i in range(0, len(docs), batch):
            chunk = docs[i:i + batch]
            encs = tok.encode_batch(chunk)
            for j, enc in enumerate(encs):
                ids = np.asarray(enc.ids, dtype=np.uint16)
                if doc_level_split:
                    split = "val" if (i + j) in val_idx else "train"
                    ids.tofile(writers[split])
                    np.asarray([eos_id], dtype=np.uint16).tofile(writers[split])
                    counts[split] += len(ids) + 1
                else:
                    n_tail = max(1, int(len(ids) * args.val_ratio))
                    head, tail = ids[:-n_tail], ids[-n_tail:]
                    head.tofile(writers["train"])
                    np.asarray([eos_id], dtype=np.uint16).tofile(writers["train"])
                    tail.tofile(writers["val"])
                    np.asarray([eos_id], dtype=np.uint16).tofile(writers["val"])
                    counts["train"] += len(head) + 1
                    counts["val"] += len(tail) + 1
            print(f"\r[encode] {min(i+batch, len(docs))}/{len(docs)} docs", end="")
        print()
    finally:
        for w in writers.values():
            w.close()

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "train_tokens": counts["train"],
        "val_tokens": counts["val"],
        "docs": len(docs),
        "chars": total_chars,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[done] train={counts['train']/1e6:.2f}M tokens  val={counts['val']/1e6:.2f}M tokens")
    print(f"[done] bytes/token = {total_chars/counts['train']:.2f}")


if __name__ == "__main__":
    main()
