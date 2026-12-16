"""Measure arithmetic accuracy of a trained checkpoint.

Generates problems with a DIFFERENT seed than the training data, so reported
numbers are not a copy of the training file.

Usage:
    python tools/eval_arith.py --ckpt runs\base\best.pt `
        --tokenizer data\bode_bin\tokenizer.json --problems 200
"""
import argparse
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig, generate

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

NUM = re.compile(r"-?\d+")


def make_problems(n, seed=999, wide=False, small=False):
    rng = random.Random(seed)
    items = []
    hi = 9 if small else (999 if wide else 99)
    mul_hi = 9 if small else 20
    for _ in range(n):
        op = rng.choice(["add", "sub", "mul", "div"])
        if op == "add":
            a, b = rng.randint(0, hi), rng.randint(0, hi)
            q, ans = f"{a}加{b}等于几？", a + b
        elif op == "sub":
            a, b = rng.randint(0, hi), rng.randint(0, hi)
            if b > a:
                a, b = b, a
            q, ans = f"{a}减{b}等于几？", a - b
        elif op == "mul":
            a, b = rng.randint(0, mul_hi), rng.randint(0, mul_hi)
            q, ans = f"{a}乘{b}等于几？", a * b
        else:
            b = rng.randint(1, mul_hi)
            c = rng.randint(0, mul_hi)
            a = b * c
            q, ans = f"{a}除以{b}等于几？", a // b
        items.append((op, f"问：{q}", str(ans)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--problems", type=int, default=200)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--wide", action="store_true", help="include 3-digit add/sub (generalization test)")
    ap.add_argument("--small", action="store_true", help="restrict to 0..9 (closed-domain eval)")
    args = ap.parse_args()

    torch.manual_seed(0)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = ckpt["meta"].get("eos_id", 0)

    stats = {}
    for op, prompt, expected in make_problems(args.problems, args.seed, args.wide, args.small):
        idx = torch.tensor([tok.encode(prompt).ids or [eos_id]], dtype=torch.long)
        out = generate(model, idx, 24, temperature=0.0, top_k=1)[0].tolist()
        text = tok.decode(out)
        tail = text.split("答：")[1] if "答：" in text else text
        m = re.search(r"等于\s*(\d+)", tail)
        if m:
            got = m.group(1)
        else:
            nums = NUM.findall(tail)
            got = nums[-1] if nums else ""
        s = stats.setdefault(op, [0, 0])
        s[1] += 1
        s[0] += int(got == expected)

    print(f"{'type':8s} {'correct':>8s} {'total':>6s} {'acc':>8s}")
    for op, (ok, tot) in stats.items():
        print(f"{op:8s} {ok:8d} {tot:6d} {ok/tot:8.1%}")
    all_ok = sum(v[0] for v in stats.values())
    all_tot = sum(v[1] for v in stats.values())
    print(f"{'overall':8s} {all_ok:8d} {all_tot:6d} {all_ok/all_tot:8.1%}")


if __name__ == "__main__":
    main()
