"""Generate text from a checkpoint.

Usage:
    python sample.py --ckpt runs/base/best.pt --tokenizer data/my_bin/tokenizer.json --prompt "你好"
"""
import argparse
import sys

import torch

from model import GPT, GPTConfig, generate

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = ckpt["meta"].get("eos_id", 0)

    ids = tok.encode(args.prompt).ids if args.prompt else []
    idx = torch.tensor([ids or [eos_id]], dtype=torch.long)
    out = generate(model, idx, args.tokens, args.temperature, args.top_k)[0].tolist()
    print(tok.decode(out))


if __name__ == "__main__":
    main()
