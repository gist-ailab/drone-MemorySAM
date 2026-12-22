#!/usr/bin/env python3
"""Hold a CUDA allocation and keep the GPU visibly busy with a throttled dummy load.

[user 2026-12-23] 점유 중인 GPU 의 사용률이 0% 이면 안 된다("더미라도 돌고있어야해, 저장하지 않고 지워지더라도").
- 결과를 저장하지 않는 행렬곱만 돌린다(디스크 쓰기 없음).
- 주기(--cycle)마다 --duty 비율만큼만 연산하고 나머지는 쉰다 → 사용률이 0 이 아니되 전력·온도를 낮게 둔다.
- 온도가 --max-temp 이상이면 duty 를 절반으로(최소 0.05), --max-temp − 10 아래로 내려가면 원래 duty 로 되돌린다.
- SIGTERM/SIGINT 를 받으면 연산 단위(수 ms) 안에 멈추고 메모리를 놓는다.
"""

import argparse
import os
import signal
import subprocess
import time


def gpu_temperature():
    """CUDA_VISIBLE_DEVICES(인덱스 또는 UUID)의 온도. 못 읽으면 None."""
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not dev:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gb", type=float, default=20.0)
    parser.add_argument("--duty", type=float, default=0.3, help="fraction of each cycle spent computing")
    parser.add_argument("--cycle", type=float, default=1.0, help="seconds per compute/sleep cycle")
    parser.add_argument("--max-temp", type=int, default=80)
    parser.add_argument("--period", type=float, default=None, help="deprecated, ignored")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.gb <= 0 or not (0 < args.duty <= 1) or args.cycle <= 0:
        parser.error("--gb > 0, 0 < --duty <= 1, --cycle > 0")

    import torch

    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    torch.cuda.set_device(0)
    a = torch.randn((2048, 2048), dtype=torch.float32, device="cuda:0")
    b = torch.randn((2048, 2048), dtype=torch.float32, device="cuda:0")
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
        f"[gpu_hold] label={args.label} held={requested / (1024 ** 3):.1f}GiB duty={args.duty} "
        f"cycle={args.cycle}s max_temp={args.max_temp} pid={os.getpid()}",
        flush=True,
    )
    duty = args.duty
    next_temp_check = 0.0
    try:
        while not stop:
            now = time.monotonic()
            if now >= next_temp_check:
                temp = gpu_temperature()
                if temp is not None:
                    if temp >= args.max_temp and duty > 0.05:
                        duty = max(0.05, duty / 2)
                        print(f"[gpu_hold] temp={temp}C -> duty {duty:.2f}", flush=True)
                    elif temp < args.max_temp - 10 and duty < args.duty:
                        duty = args.duty
                        print(f"[gpu_hold] temp={temp}C -> duty {duty:.2f}", flush=True)
                next_temp_check = now + 30.0
            busy_until = now + duty * args.cycle
            while not stop and time.monotonic() < busy_until:
                torch.mm(a, b, out=out)      # 결과는 버린다(저장 없음)
                torch.cuda.synchronize()
            rest_until = now + args.cycle
            while not stop and time.monotonic() < rest_until:
                time.sleep(max(0.0, min(0.05, rest_until - time.monotonic())))
    finally:
        del allocation
        del a, b, out
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
