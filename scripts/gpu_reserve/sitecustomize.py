"""환경 변수로 요청한 단일 GPU 메모리 예약을 Python 시작 시 적용한다."""

import os


if "GPU_RESERVE_GB" in os.environ or "GPU_RESERVE_FRAC" in os.environ:
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        import sys

        print("[gpu_reserve] warning: CUDA_VISIBLE_DEVICES가 없어 예약을 건너뜁니다", file=sys.stderr)
    else:
        import sys
        from pathlib import Path

        import torch

        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from tools.gpu_reserve import protect_cache, reserve

        # 자식 파이썬 프로세스(subprocess 로 부르는 도구 등)가 같은 GPU 를 다시 예약하지 않도록 환경 변수를 지운다.
        gb = os.environ.pop("GPU_RESERVE_GB", None)
        frac = os.environ.pop("GPU_RESERVE_FRAC", None)
        reserve(
            gb=float(gb) if gb is not None else None,
            frac=float(frac) if frac is not None else None,
            margin_gb=float(os.environ.get("GPU_RESERVE_MARGIN_GB", "1.0")),
            device=0,
        )
        protect_cache()
