"""Interactive chat with the tiny model.

    python chat.py --ckpt runs\tiny_masked\best.pt --tokenizer data\tiny_masked\tokenizer.json

Type 'quit' to exit. The model was trained on Q&A format, so it works best
with short, factual questions from its training distribution.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig, generate

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--tokens", type=int, default=60)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = ckpt["meta"].get("eos_id", 0)
    print(f"loaded {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")
    print("输入问题（输入 quit 退出）:")
    print("-" * 50)

    while True:
        q = input("你: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        prompt = q if q.startswith("问：") else f"问：{q}"
        idx = torch.tensor([tok.encode(prompt).ids or [eos_id]], dtype=torch.long)
        out = generate(model, idx, args.tokens, args.temperature, args.top_k)[0].tolist()
        text = tok.decode(out)
        answer = text.split("答：", 1)[1] if "答：" in text else text
        # cut off the model's hallucinated follow-up questions
        for marker in ("\n\n问：", "\n问：", "答："):
            if marker in answer:
                answer = answer.split(marker, 1)[0]
        print("Bode:", answer.strip())
        print("-" * 50)


if __name__ == "__main__":
    main()
