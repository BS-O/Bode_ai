"""Normalize a raw corpus folder into clean UTF-8 (no BOM) .txt files.

- strip BOM, CRLF -> LF, trailing whitespace
- collapse 3+ blank lines to 1
- unify dialogue markers: 用户：/助手：/Q:/A:  ->  问：/答：
- report per-file stats, duplicate lines, token estimate

Usage:
    python tools/normalize.py --input "C:\\Users\\38495\\Desktop\\语料" --out data\\bode_clean
"""
import argparse
import collections
import glob
import os
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DIALOG = [
    (re.compile(r"^\s*用户\s*[：:]\s*"), "问："),
    (re.compile(r"^\s*助手\s*[：:]\s*"), "答："),
    (re.compile(r"^\s*Q\s*[：:]\s*", re.I), "问："),
    (re.compile(r"^\s*A\s*[：:]\s*", re.I), "答："),
]


def clean_text(text: str) -> str:
    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    blank = 0
    for raw in text.split("\n"):
        line = raw.rstrip()
        for pat, rep in DIALOG:
            if pat.match(line):
                line = pat.sub(rep, line, count=1)
                break
        if not line.strip():
            blank += 1
            if blank <= 1:
                lines.append("")
            continue
        blank = 0
        lines.append(line)
    return "\n".join(lines).strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input, "**", "*.txt"), recursive=True))
    if not files:
        raise SystemExit(f"no .txt under {args.input}")

    total_chars = 0
    all_lines = []
    for path in files:
        raw = open(path, "rb").read()
        text = raw.decode("utf-8-sig")
        out = clean_text(text)
        dst = os.path.join(args.out, os.path.basename(path))
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
        total_chars += len(out)
        all_lines.extend(out.split("\n"))
        print(f"{os.path.basename(path):10s} {len(text):7d} -> {len(out):7d} chars")

    # merged corpus (handy for inspection / single-file workflows)
    merged = os.path.join(args.out, "_all.txt")
    with open(merged, "w", encoding="utf-8", newline="\n") as f:
        for path in files:
            name = os.path.basename(path)
            with open(os.path.join(args.out, name), encoding="utf-8") as g:
                f.write(f"【{name}】\n\n")
                f.write(g.read())
                f.write("\n")

    lines = [l for l in all_lines if l.strip()]
    counter = collections.Counter(lines)
    dup = sum(v - 1 for v in counter.values() if v > 1)
    print(f"\ntotal {total_chars} chars | {len(lines)} lines | duplicate lines {dup}")
    print(f"rough tokens (1 chinese char ~= 1 token): {total_chars/1e6:.2f}M")
    print("remaining mixed markers:",
          sum(1 for l in lines if l.startswith(("用户：", "助手：", "Q:", "A:"))))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
