"""Benchmark the 35M config on this CPU to pick block_size / batch_size."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CFG = dict(vocab_size=8192, block_size=1024, n_layer=12, n_head=8, n_embd=512, hidden=1024)


def run(thread_count, B, T, steps=3):
    torch.manual_seed(0)
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cfg = GPTConfig(**{**CFG, "block_size": T})
    model = GPT(cfg)
    n = model.num_params()
    opt = model.configure_optimizers(0.1, 6e-4, (0.9, 0.95))
    x = torch.randint(0, cfg.vocab_size, (B, T))
    y = torch.randint(0, cfg.vocab_size, (B, T))

    def step():
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    step()
    t0 = time.time()
    for _ in range(steps):
        step()
    dt = (time.time() - t0) / steps
    tok = B * T / dt
    gflops = 6 * n * B * T / dt / 1e9
    print(f"threads={thread_count} B={B} T={T:4d}: {dt:5.2f}s/step  "
          f"{tok:5.0f} tok/s  {gflops:5.1f} GFLOPS  "
          f"40M tok={40e6/tok/3600:5.1f}h  80M tok={80e6/tok/3600:5.1f}h")


def main():
    m = GPT(GPTConfig(**CFG))
    print(f"[model] {m.num_params()/1e6:.2f}M params "
          f"({m.num_params(True)/1e6:.2f}M non-embedding)")
    del m
    for th in (2, 4):
        for B, T in ((1, 512), (1, 1024), (1, 2048), (2, 1024)):
            run(th, B, T, steps=2)


if __name__ == "__main__":
    main()
