"""Build the second Bode fine-tune set: fixes the "你会做什么" mix-up,
adds small arithmetic pairs, and uses more replay text so story ability
does not decay.

    python tools/build_ft2.py --out data\\bode_ft2
"""
import argparse
import os
import random
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BODE_QA = "data/corpus35/bode_qa.txt"
REPLAY_DIRS = ("data/corpus_add/tinystories_zh.txt", "data/corpus_add/wiki_zh.txt")

# Pairs the model kept missing, plus a few arithmetic answers it never saw.
EXTRA = [
    ("问：你会做什么？", "答：我会回答问题、聊天、帮你查资料，还能做加减乘除。"),
    ("问：1+1等于几？", "答：1加1等于2。"),
    ("问：1加1等于几？", "答：等于2。"),
    ("问：2+2等于几？", "答：2加2等于4。"),
    ("问：2加2等于几？", "答：等于4。"),
    ("问：3+7等于几？", "答：3加7等于10。"),
    ("问：10-4等于几？", "答：10减4等于6。"),
    ("问：5乘6等于几？", "答：5乘6等于30。"),
    ("问：10除以2等于几？", "答：10除以2等于5。"),
    ("问：你叫什么名字？", "答：我叫Bode，由BS(Blocksoft)研发。"),
    ("问：你喜欢什么颜色？", "答：我喜欢蓝色。"),
    ("问：你会做什么？", "答：我会回答问题、陪你聊天、帮你查资料，也能做一些简单的计算。"),
    # Common colloquial variants (retrieval aliases).
    ("问：你能做什么？", "答：我会回答问题、聊天、帮你查资料，还能做一些简单的计算。"),
    ("问：你能干啥？", "答：我会回答问题、聊天、帮你查资料，还能做一些简单的计算。"),
    ("问：你会什么？", "答：我会回答问题、聊天、帮你查资料，还能做一些简单的计算。"),
    ("问：你几岁？", "答：我今年三岁了。"),
    ("问：你叫什么？", "答：我叫Bode。"),
    ("问：你叫啥？", "答：我叫Bode。"),
    ("问：今天天气如何？", "答：我查不到实时天气，建议你看看天气预报。"),
    ("问：天气怎么样？", "答：我查不到实时天气，建议你看看天气预报。"),
]

# How many times each question is sampled (default 1).
WEIGHT = {
    "问：你会做什么？": 5,
    "问：你叫什么名字？": 2,
}


def load_pairs(path):
    pairs, seen = [], set()
    text = open(path, encoding="utf-8").read()
    for block in text.split("\n\n"):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if len(lines) != 2 or not lines[0].startswith("问：") or not lines[1].startswith("答："):
            continue
        if lines[0] in seen:
            continue
        seen.add(lines[0])
        pairs.append((lines[0], lines[1]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bode_blocks", type=int, default=20000)
    ap.add_argument("--replay_docs", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    pairs = load_pairs(BODE_QA)
    print(f"[pairs] from corpus: {len(pairs)}")
    seen = {q for q, _ in pairs}
    for q, a in EXTRA:
        if q not in seen:
            pairs.append((q, a))
            seen.add(q)
    print(f"[pairs] after extras: {len(pairs)}")

    weights = [WEIGHT.get(q, 1) for q, _ in pairs]
    picked = rng.choices(pairs, weights=weights, k=args.bode_blocks)
    with open(os.path.join(args.out, "bode.txt"), "w", encoding="utf-8", newline="\n") as f:
        for q, a in picked:
            f.write(f"{q}\n{a}\n\n")

    replay = []
    for name in REPLAY_DIRS:
        if not os.path.exists(name):
            print(f"[replay] missing {name}, skipped")
            continue
        with open(name, encoding="utf-8") as f:
            replay.extend(d.strip() for d in f.read().split("\n\n") if d.strip())
    rng.shuffle(replay)
    replay = replay[: args.replay_docs]
    with open(os.path.join(args.out, "replay.txt"), "w", encoding="utf-8", newline="\n") as f:
        for d in replay:
            f.write(d.replace("\n", " ") + "\n\n")

    print(f"[write] bode blocks: {args.bode_blocks}, replay docs: {len(replay)}")
    print(f"[write] {args.out}")


if __name__ == "__main__":
    main()
