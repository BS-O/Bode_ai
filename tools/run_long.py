"""Run the long training in resumable 6-hour chunks, automatically.

Usage:
    python tools/run_long.py
    # or with logging:
    python tools/run_long.py 2>&1 | Tee-Object -FilePath runs\train.log

Stops when checkpoint step >= MAX_STEPS. Ctrl+C pauses safely (last checkpoint kept).
"""
import os
import subprocess
import sys
import time

MAX_STEPS = 5072
DATA = "data/corpus35_bin"
OUT = "runs/base"
CHUNK_HOURS = 6

READ_STEP = (
    "import torch,sys;"
    "c=torch.load('runs/base/ckpt.pt',map_location='cpu',weights_only=False);"
    "print(c['step'])"
)


def current_step():
    if not os.path.exists(os.path.join(OUT, "ckpt.pt")):
        return 0
    r = subprocess.run([sys.executable, "-c", READ_STEP], capture_output=True, text=True)
    if r.returncode != 0:
        return 0
    try:
        return int(r.stdout.strip())
    except ValueError:
        return 0


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"[launcher] target {MAX_STEPS} steps, chunks of {CHUNK_HOURS}h", flush=True)
    chunk = 0
    while True:
        step = current_step()
        if step >= MAX_STEPS:
            print(f"[launcher] DONE at step {step}", flush=True)
            return
        chunk += 1
        print(f"[launcher] === chunk {chunk}, starting from step {step} ===", flush=True)
        cmd = [
            sys.executable, "-u", "train.py",
            "--data_dir", DATA,
            "--out_dir", OUT,
            "--max_steps", str(MAX_STEPS),
            "--max_hours", str(CHUNK_HOURS),
            "--resume",
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[launcher] training exited with code {r.returncode}, stopping", flush=True)
            return
        step = current_step()
        if step >= MAX_STEPS:
            print(f"[launcher] DONE at step {step}", flush=True)
            return
        print(f"[launcher] chunk {chunk} finished at step {step}, restarting in 15s", flush=True)
        time.sleep(15)


if __name__ == "__main__":
    main()
