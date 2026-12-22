#!/usr/bin/env python3
"""Hold a CUDA allocation and issue occasional small keep-alive kernels."""

import argparse
import signal
import time
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gb", type=float, default=20.0)
    parser.add_argument("--period", type=float, default=2.0)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.gb <= 0 or args.period <= 0:
        parser.error("--gb and --period must be positive")

    import torch

    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    torch.cuda.set_device(0)
    a = torch.ones((2048, 2048), dtype=torch.float32, device="cuda:0")
    b = torch.ones((2048, 2048), dtype=torch.float32, device="cuda:0")
    out = torch.empty_like(a)
    torch.mm(a, b, out=out)
    torch.cuda.synchronize()
    requested = int(args.gb * (1024 ** 3))
    allocation = None
    for attempt in range(6):
        try:
            allocation = torch.empty(requested, dtype=torch.uint8, device="cuda:0")
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if attempt == 5:
                raise
            requested //= 2

    print(
        f"[gpu_hold] label={args.label} held={requested / (1024 ** 3):.1f}GiB pid={os.getpid()}",
        flush=True,
    )
    try:
        while not stop:
            torch.mm(a, b, out=out)
            torch.cuda.synchronize()
            deadline = time.monotonic() + args.period
            while not stop and time.monotonic() < deadline:
                time.sleep(max(0.0, min(0.2, deadline - time.monotonic())))
    finally:
        del allocation
        del a, b, out
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
