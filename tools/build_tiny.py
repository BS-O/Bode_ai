"""Build a closed-domain corpus a 3M model can actually memorize.

Strategy:
  - exhaustive 0..9 add/sub/mul/div Q&A (345 unique pairs), repeated N times
  - identity / vocab / facts Q&A repeated N times
  -> small enough to fully cover, large enough for a tiny transformer to memorize

Usage:
    python tools/build_tiny.py --out data\tiny_corpus --repeat 20
"""
import argparse
import os
import random
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def arithmetic(verbose=False):
    items = []
    def add(a, op, b, c):
        ans = f"答：{a}{op}{b}等于{c}。" if verbose else f"答：{c}。"
        items.append((f"问：{a}{op}{b}等于几？", ans))
    for a in range(10):
        for b in range(10):
            add(a, "加", b, a + b)
            if a >= b:
                add(a, "减", b, a - b)
            add(a, "乘", b, a * b)
            if b != 0 and a % b == 0:
                add(a, "除以", b, a // b)
    return items


def qa_blocks():
    blocks = []
    for rel in ("bode_clean/04.txt", "bode_clean/19.txt",
                "bode_expand/facts_qa.txt", "bode_expand/vocab_qa.txt"):
        p = os.path.join(SRC, rel)
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8").read()
        for b in text.split("\n\n"):
            b = b.strip()
            if b.startswith("问：") and "\n答：" in b:
                blocks.append(b)
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--arith_repeat", type=int, default=0, help="0 = use --repeat")
    ap.add_argument("--chat_repeat", type=int, default=0, help="0 = use --repeat*2")
    ap.add_argument("--verbose_answer", action="store_true", help="answer restates the question (best accuracy)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    arith = arithmetic(args.verbose_answer)
    chat = qa_blocks()
    ar_rep = args.arith_repeat or args.repeat
    ch_rep = args.chat_repeat or args.repeat * 2
    rng = random.Random(args.seed)
    print(f"unique: {len(arith)} arithmetic pairs, {len(chat)} chat/fact Q&A blocks "
          f"(arith x{ar_rep}, chat x{ch_rep})")

    with open(os.path.join(args.out, "arith10.txt"), "w", encoding="utf-8", newline="\n") as f:
        for _ in range(ar_rep):
            rng.shuffle(arith)
            for q, a in arith:
                f.write(f"{q}\n{a}\n\n")
    with open(os.path.join(args.out, "bode_qa.txt"), "w", encoding="utf-8", newline="\n") as f:
        for _ in range(ch_rep):
            rng.shuffle(chat)
            for b in chat:
                f.write(b + "\n\n")

    total = sum(os.path.getsize(os.path.join(args.out, n))
                for n in os.listdir(args.out))
    print(f"written ~{total/1e6:.2f}M chars to {args.out}")


if __name__ == "__main__":
    main()
