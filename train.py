r"""CPU-friendly training loop with checkpoint/resume, cosine LR, ETA and time budget.

Defaults target the 35M config: --batch_size 2 --block_size 1024 --n_layer 12
--n_head 8 --n_embd 512 --hidden 1024 (~35.7M params).

Examples:
    # quick smoke test
    python train.py --data_dir data\my_bin --out_dir runs\smoke --max_steps 20 \
        --batch_size 1 --block_size 512 --grad_accum 1 --eval_interval 10 --eval_iters 2

    # real run (6h chunks, resumable)
    python train.py --data_dir data\my_bin --out_dir runs\base --max_steps 5000 \
        --max_hours 6 --resume
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, generate

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_steps", type=int, default=60000)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--n_layer", type=int, default=12)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--n_embd", type=int, default=512)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--sample_tokens", type=int, default=120)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max_hours", type=float, default=0.0, help="0 = no limit")
    p.add_argument("--resume", action="store_true", help="resume from out_dir/ckpt.pt if present")
    p.add_argument("--compile", action="store_true", help="torch.compile (needs MSVC on Windows)")
    p.add_argument("--use_answer_mask", action="store_true",
                   help="compute loss only on tokens marked as answers (see tools/prepare_masked.py)")
    return p.parse_args()


def get_lr(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if step >= args.max_steps:
        return args.min_lr
    ratio = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


def masked_loss(logits, y, m):
    ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), reduction="none")
    return (ce * m.reshape(-1)).sum() / m.sum().clamp(min=1)


def make_batch(data, block_size, batch_size, mask=None):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    m = None
    if mask is not None:
        m = torch.stack([torch.from_numpy(mask[i + 1:i + 1 + block_size].astype(np.float32)) for i in ix])
    return x, y, m


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, iters, masks=None):
    model.eval()
    out = {}
    for name, data in splits.items():
        m = masks[name] if masks else None
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y, mb = make_batch(data, block_size, batch_size, m)
            if mb is None:
                _, loss = model(x, y)
            else:
                logits, _ = model(x)
                loss = masked_loss(logits, y, mb)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def save_ckpt(path, model, optimizer, step, best_val, cfg, meta):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "config": cfg.__dict__,
        "meta": meta,
    }, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = None
    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(tok_path)
    vocab_size = meta["vocab_size"]
    eos_id = meta.get("eos_id", 0)
    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    print(f"[data] train={len(train_data)/1e6:.2f}M tok  val={len(val_data)/1e6:.2f}M tok  vocab={vocab_size}")
    masks = None
    if args.use_answer_mask:
        masks = {
            "train": np.memmap(os.path.join(args.data_dir, "answer_mask_train.bin"), dtype=np.uint8, mode="r"),
            "val": np.memmap(os.path.join(args.data_dir, "answer_mask_val.bin"), dtype=np.uint8, mode="r"),
        }
        print(f"[data] answer tokens: train={meta.get('train_answer_tokens', 0)} "
              f"({masks['train'].mean():.1%}), val={meta.get('val_answer_tokens', 0)}")

    cfg = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        hidden=args.hidden,
    )
    model = GPT(cfg)
    if args.compile:
        model = torch.compile(model)
    n_all = model.num_params() if not args.compile else model._orig_mod.num_params()
    n_noemb = model.num_params(non_embedding=True) if not args.compile else model._orig_mod.num_params(non_embedding=True)
    print(f"[model] {n_all/1e6:.2f}M params total, {n_noemb/1e6:.2f}M non-embedding")

    opt = model.configure_optimizers(args.weight_decay, args.lr, (0.9, 0.95))

    start_step, best_val = 0, float("inf")
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer") is not None:
            opt.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt["best_val"]
        print(f"[resume] step={start_step} best_val={best_val:.4f}")

    tok_per_step = args.batch_size * args.block_size * args.grad_accum
    print(f"[plan] {tok_per_step} tok/optimizer-step, "
          f"{args.max_steps} steps = {tok_per_step*args.max_steps/1e6:.1f}M tokens")

    splits = {"train": train_data, "val": val_data}
    t0 = time.time()
    tokens_done = 0
    last_log_t = t0
    last_log_tokens = 0

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args)
        for g in opt.param_groups:
            g["lr"] = lr

        for _ in range(args.grad_accum):
            x, y, mb = make_batch(train_data, args.block_size, args.batch_size,
                                  masks["train"] if masks else None)
            if mb is None:
                _, loss = model(x, y)
            else:
                logits, _ = model(x)
                loss = masked_loss(logits, y, mb)
            (loss / args.grad_accum).backward()
            tokens_done += x.numel()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % args.log_interval == 0:
            now = time.time()
            dt = now - last_log_t
            dt_tok = tokens_done - last_log_tokens
            last_log_t, last_log_tokens = now, tokens_done
            tok_s = dt_tok / max(dt, 1e-9)
            elapsed = now - t0
            steps_left = args.max_steps - step
            eta_h = steps_left * tok_per_step / max(tok_s, 1e-9) / 3600
            print(f"step {step:6d} | loss {loss.item():.4f} | lr {lr:.2e} | "
                  f"{tok_s:5.0f} tok/s | elapsed {elapsed/3600:.2f}h | eta {eta_h:.1f}h")

        if step > 0 and (step % args.eval_interval == 0 or step == args.max_steps - 1):
            losses = estimate_loss(model, splits, args.block_size, args.batch_size,
                                   args.eval_iters, masks)
            print(f"  >> eval step {step}: train {losses['train']:.4f} | val {losses['val']:.4f}")
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_ckpt(os.path.join(args.out_dir, "best.pt"), model, opt, step, best_val, cfg, meta)
            if args.sample_tokens > 0 and tokenizer is not None:
                prompt = torch.tensor([[eos_id]], dtype=torch.long)
                out = generate(model, prompt, args.sample_tokens, temperature=0.8, top_k=50)[0].tolist()
                text = tokenizer.decode(out[1:]).replace("\n", " ")
                print(f"  >> sample: {text[:300]}".encode("utf-8", "replace").decode("utf-8"))
            save_ckpt(ckpt_path, model, opt, step, best_val, cfg, meta)
            print(f"  >> saved {ckpt_path}")

        if args.max_hours > 0 and (time.time() - t0) / 3600 >= args.max_hours:
            save_ckpt(ckpt_path, model, opt, step, best_val, cfg, meta)
            print(f"[stop] time budget reached at step {step}, checkpoint saved. Re-run with --resume.")
            return

    save_ckpt(ckpt_path, model, opt, args.max_steps, best_val, cfg, meta)
    print(f"[done] total {(time.time()-t0)/3600:.2f}h, best val {best_val:.4f}")


if __name__ == "__main__":
    main()
