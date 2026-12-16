"""Expand the hand-written corpus with mechanically derivable data.

Three generators, all matching the existing corpus style:
  1) arithmetic   -- lines like "12+34=46" / "问：12加34等于几？答：12加34等于46。"
  2) facts        -- "约170万年前，元谋人..." -> two Q&A forms
  3) vocab        -- "勤奋：努力不懈" -> "问：勤奋是什么意思？答：..."

Usage:
    python tools/expand.py --input data\\bode_clean --out data\\bode_expand --arith-lines 300000
"""
import argparse
import glob
import os
import random
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TIME_WORDS = ("年", "世纪", "时期", "朝代", "距今", "代，", "战国", "西汉", "东汉", "春秋", "商代")

DATE = re.compile(
    r"^(约|不晚于|早于)?\s*("
    r"公元前?\s*\d+\s*(?:世纪|年)(?:\s*[至到]\s*(?:公元前?\s*)?\d+\s*(?:世纪|年))?"
    r"|公元\s*\d+\s*(?:世纪|年)"
    r"|距今\s*(?:约|不少于)?\s*\d+(?:\s*[至到]\s*\d+)?\s*(?:多年|万年|年)"
    r")"
)


def gen_arithmetic(n, seed=0):
    rng = random.Random(seed)
    out, seen = [], set()

    def push(s):
        if s not in seen:
            seen.add(s)
            out.append(s)

    while len(out) < n:
        kind = rng.choices(
            ["add", "sub", "mul", "div", "qa_add", "qa_sub", "qa_mul", "qa_div"],
            weights=[20, 15, 10, 5, 25, 10, 10, 5],
        )[0]
        if kind in ("add", "qa_add"):
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            if rng.random() < 0.15:
                a, b = rng.randint(100, 999), rng.randint(0, 99)
            c = a + b
            push(f"{a}+{b}={c}" if kind == "add" else f"问：{a}加{b}等于几？\n答：{a}加{b}等于{c}。")
        elif kind in ("sub", "qa_sub"):
            a = rng.randint(0, 99)
            b = rng.randint(0, a)
            c = a - b
            push(f"{a}-{b}={c}" if kind == "sub" else f"问：{a}减{b}等于几？\n答：{a}减{b}等于{c}。")
        elif kind in ("mul", "qa_mul"):
            a, b = rng.randint(0, 20), rng.randint(0, 20)
            c = a * b
            push(f"{a}*{b}={c}" if kind == "mul" else f"问：{a}乘{b}等于几？\n答：{a}乘{b}等于{c}。")
        else:
            b = rng.randint(1, 20)
            c = rng.randint(0, 20)
            a = b * c
            push(f"{a}/{b}={c}" if kind == "div" else f"问：{a}除以{b}等于几？\n答：{a}除以{b}等于{c}。")
    return out


def gen_facts(lines):
    out, seen = [], set()
    pat = re.compile(r"^(?:\d+[.、]\s*)?(.+)$")
    for line in lines:
        s = line.strip()
        m = pat.match(s)
        if not m:
            continue
        body = m.group(1)
        if not DATE.match(body):
            continue
        parts = body.split("，", 1)
        if len(parts) != 2:
            continue
        when, what = parts[0].strip(), parts[1].strip()
        if not (4 <= len(what) <= 120):
            continue
        if not what.endswith(("。", "！", "？")):
            what += "。"
        q1 = f"问：{when}发生了什么？\n答：{what}"
        q2 = f"问：{what[:-1]}。这件事发生在什么时候？\n答：{when}。"
        for q in (q1, q2):
            if q not in seen:
                seen.add(q)
                out.append(q)
    return out


def gen_vocab(lines):
    out, seen = [], set()
    bad_prefix = ("故事", "第", "例", "篇", "章", "节", "问：", "答：", "【",
                  "一、", "二、", "三、", "四、", "五、", "六、", "七、", "八、")
    syn = re.compile(r"^([\u4e00-\u9fff]{1,6})[：:](近义词|反义词)是(.+?)。?$")
    defi = re.compile(r"^([\u4e00-\u9fff]{2,5})[：:](.{2,80})$")

    def push(s):
        if s not in seen:
            seen.add(s)
            out.append(s)

    for line in lines:
        s = line.strip()
        if not s or s.startswith(bad_prefix):
            continue
        m = syn.match(s)
        if m:
            word, rel, val = m.group(1), m.group(2), m.group(3)
            push(f"问：{word}的{rel}是什么？\n答：{val}。")
            continue
        m = defi.match(s)
        if m:
            word, mean = m.group(1), m.group(2)
            if "：" in mean or ":" in mean:
                continue
            if mean.startswith(("近义词", "反义词")):
                continue
            push(f"问：{word}是什么意思？\n答：{word}：{mean}")
    return out


def write(path, chunks):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(c)
            f.write("\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="normalized corpus folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arith-lines", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    lines = []
    for p in sorted(glob.glob(os.path.join(args.input, "*.txt"))):
        if os.path.basename(p).startswith("_"):
            continue
        with open(p, encoding="utf-8") as f:
            lines.extend(f.read().split("\n"))

    arith = gen_arithmetic(args.arith_lines, args.seed)
    facts = gen_facts(lines)
    vocab = gen_vocab(lines)

    write(os.path.join(args.out, "arith.txt"), arith)
    write(os.path.join(args.out, "facts_qa.txt"), facts)
    write(os.path.join(args.out, "vocab_qa.txt"), vocab)

    def stat(name, items):
        chars = sum(len(i) + 2 for i in items)
        print(f"{name:14s} {len(items):7d} items  {chars/1e6:6.2f}M chars  ~{chars/1e6:5.2f}M tokens")

    stat("arith", arith)
    stat("facts_qa", facts)
    stat("vocab_qa", vocab)
    total = sum(len(i) + 2 for i in arith + facts + vocab)
    print(f"{'total':14s} {'':7s}         {total/1e6:6.2f}M chars  ~{total/1e6:5.2f}M tokens")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
