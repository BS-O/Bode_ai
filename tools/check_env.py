"""Environment check for the 35M CPU training project."""
import ctypes
import os
import platform
import shutil
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
import tokenizers


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def main():
    print(f"python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"torch       : {torch.__version__}  (cuda available: {torch.cuda.is_available()})")
    print(f"numpy       : {np.__version__}")
    print(f"tokenizers  : {tokenizers.__version__}")
    print(f"cpu count   : logical={os.cpu_count()}, torch threads={torch.get_num_threads()}")
    print(f"processor   : {platform.processor() or 'n/a'}")

    if sys.platform == "win32":
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        print(f"memory      : total {m.ullTotalPhys/2**30:.1f} GB, available {m.ullAvailPhys/2**30:.1f} GB")

    d = shutil.disk_usage(os.getcwd())
    print(f"disk (C:)   : free {d.free/2**30:.1f} GB / total {d.total/2**30:.1f} GB")

    # fused kernels / compiler availability matter for CPU speed
    try:
        print(f"mkldnn      : {torch.backends.mkldnn.is_available()}")
    except Exception as e:
        print(f"mkldnn      : unavailable ({e})")
    try:
        subprocess.run(["cl"], capture_output=True, check=False, timeout=5)
        print("MSVC cl.exe : found (torch.compile usable)")
    except Exception:
        print("MSVC cl.exe : NOT found (torch.compile disabled)")

    # end-to-end smoke: tiny forward/backward on CPU
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model import GPT, GPTConfig
    cfg = GPTConfig(vocab_size=512, block_size=128, n_layer=2, n_head=4, n_embd=128, hidden=256)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 128))
    _, loss = model(x, x)
    loss.backward()
    print(f"smoke test  : OK, loss={loss.item():.3f}, params={model.num_params()/1e6:.2f}M")
    print(f"cwd         : {os.getcwd()}")


if __name__ == "__main__":
    main()
