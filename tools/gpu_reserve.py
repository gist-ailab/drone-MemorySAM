"""학습·평가 시작 시 GPU 메모리를 PyTorch 캐시에 미리 예약한다.

예: CUDA_VISIBLE_DEVICES=0 GPU_RESERVE_GB=20 PYTHONPATH=<repo>/scripts/gpu_reserve:$PYTHONPATH python val.py ...
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 와 함께 써도 된다. DDP는 지원하지 않는다.
"""

import sys

import torch


_GIB = 1024 ** 3


def reserve(gb=None, frac=None, margin_gb=1.0, device=None) -> int:
    """요청량을 일시 할당해 캐싱 할당기에 남기고, 성공한 바이트 수를 반환한다."""
    if gb is None and frac is None:
        raise ValueError("gb 또는 frac 중 하나를 지정해야 합니다")

    if device is None:
        device = torch.cuda.current_device()

    free_before, total = torch.cuda.mem_get_info(device)
    requested = gb * _GIB if gb is not None else frac * total
    target = int(min(requested, max(0, free_before - margin_gb * _GIB)))
    if target < 0:
        raise ValueError("예약량은 음수가 될 수 없습니다")

    reserved = 0
    had_oom = False
    for attempt in range(6):  # 최초 시도 + OOM 후 최대 5번 재시도
        if target == 0:
            break
        try:
            block = torch.empty(target, dtype=torch.uint8, device=device)
        except torch.cuda.OutOfMemoryError:
            had_oom = True
            target //= 2
        else:
            reserved = target
            del block
            break

    if had_oom and reserved == 0:
        print("[gpu_reserve] warning: GPU 메모리 예약에 실패했습니다", file=sys.stderr)

    print(
        f"[gpu_reserve] device={device} reserved={reserved / _GIB:.2f}GiB "
        f"free_before={free_before / _GIB:.2f}GiB",
        file=sys.stderr,
    )
    return reserved


def protect_cache():
    """다른 코드가 예약된 PyTorch 캐시를 비우지 못하게 한다."""
    if not hasattr(torch.cuda, "_gpu_reserve_orig_empty_cache"):
        torch.cuda._gpu_reserve_orig_empty_cache = torch.cuda.empty_cache

    def _no_op(*args, **kwargs):
        return None

    torch.cuda.empty_cache = _no_op
