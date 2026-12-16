"""Quick sanity test: load a checkpoint and answer a fixed question list.

    python tools/quick_test.py --ckpt runs/base/ckpt.pt \
        --tokenizer data/corpus35_bin/tokenizer.json
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig, generate  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

QUESTIONS = [
    "你叫什么名字？",
    "你是谁？",
    "请介绍一下你自己。",
    "你今年几岁了？",
    "你是男孩还是女孩？",
    "你喜欢什么颜色？",
    "你喜欢吃什么？",
    "你住在哪里？",
    "你会做什么？",
    "你有朋友吗？",
    "你怕黑吗？",
    "你能说中文吗？",
    "今天天气怎么样？",
    "1+1等于几？",
    "给我讲个故事吧",
    "从前，有一个小女孩",
    "天空是",
]

STORY_PROMPTS = {"给我讲个故事吧", "从前，有一个小女孩", "天空是"}


def clean(text: str, prompt: str) -> str:
    body = text[len(prompt):] if text.startswith(prompt) else text
    body = body.replace("问：", " ").replace("答：", " ")
    for marker in ("\n", "  "):
        while marker in body:
            body = body.replace(marker, " ")
    return body.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    print(f"[ckpt] {args.ckpt}  step={ckpt['step']}  "
          f"best_val={ckpt.get('best_val')}")
    print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    print("=" * 60)

    for q in QUESTIONS:
        if q in STORY_PROMPTS:
            prompt = q
        else:
            prompt = q if q.startswith("问：") else f"问：{q}"
        idx = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
        with torch.no_grad():
            out = generate(model, idx, args.tokens,
                           args.temperature, args.top_k)[0].tolist()
        text = tok.decode(out)
        print(f"Q: {q}")
        print(f"A: {clean(text, prompt)}")
        print("-" * 60)


if __name__ == "__main__":
    main()
