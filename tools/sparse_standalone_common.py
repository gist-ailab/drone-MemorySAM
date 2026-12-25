"""[DRN-261225-01] 희소 센서 단독 진단 공통 함수.

`ref/enc_diag2.py`(L2 체크포인트 진단)의 계산을 함수로 뽑아, 단독 학습·진단·교차
측정 도구가 같은 식을 쓰게 한다. 토큰 라벨·mIoU·유효 차원·분류기·조건 파싱·겹
나누기가 enc_diag2 와 값이 같아야 한다.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NC_DEFAULT = 19

# MUSES 조건 축(muses.py 와 같음).
_WEATHER = ('clear', 'fog', 'rain', 'snow')
_TOD = ('day', 'night')


# ── 토큰 라벨 ────────────────────────────────────────────────────────────────
def token_labels(g: torch.Tensor, h: int, nc: int = NC_DEFAULT):
    """라벨 맵 g(H,W) → h×h 격자의 (다수 클래스 y, 유효 ok).

    무시 라벨 255 를 nc 로 바꿔 one-hot → adaptive_avg_pool2d(·, h) 로 각 칸의
    클래스 비율을 구한다. y = 다수 클래스, ok = 무시 비율 0.5 미만.
    enc_diag2.py:73 과 같은 식.
    """
    oh = F.one_hot(torch.where(g == 255, nc, g), nc + 1).permute(2, 0, 1)[None].float()
    oh = F.adaptive_avg_pool2d(oh, h)[0].flatten(1).T          # (h*h, nc+1)
    y = oh[:, :nc].argmax(1)
    ok = oh[:, nc] < 0.5
    return y, ok


# ── mIoU / 혼동 행렬 ─────────────────────────────────────────────────────────
def miou_from_conf(c, nc: int = NC_DEFAULT) -> float:
    """혼동 행렬 c(nc×nc, 행=GT·열=예측) → mIoU(%). 분모 0 은 1 로. enc_diag2 miou 와 같음."""
    return 100 * float(np.nanmean(
        [c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i]) for i in range(nc)]))


def add_conf(c, g: torch.Tensor, p: torch.Tensor, nc: int = NC_DEFAULT) -> None:
    """혼동 행렬 c 에 (GT g, 예측 p) 를 누적한다(제자리). enc_diag2 add 와 같음."""
    c += np.bincount((g * nc + p).cpu().numpy(), minlength=nc * nc).reshape(nc, nc)


# ── 특징 통계(유효 차원 등) ──────────────────────────────────────────────────
def feat_stats(T: torch.Tensor):
    """한 영상의 토큰 T(N,C) → (const_share, eff_rank, dead). enc_diag2:76 stat 과 같은 식.

    const_share = 평균 벡터가 차지하는 에너지 비율, eff_rank = 공분산 고윳값 분포의
    유효 차원(엔트로피 exp), dead = 모든 토큰에서 거의 0 인 채널 비율.
    """
    c = T - T.mean(0)
    e = torch.linalg.svdvals(c) ** 2
    p = e / e.sum()
    const_share = T.mean(0).norm().item() ** 2 * len(T) / T.norm().item() ** 2
    eff_rank = torch.exp(-(p * (p + 1e-12).log()).sum()).item()
    dead = (T.abs().amax(0) < 1e-3).float().mean().item()
    return const_share, eff_rank, dead


# ── 선형·2층 분류기 구분력 ───────────────────────────────────────────────────
def fit_probe(Xt, yt, Xv, yv, kind: str = 'mlp', steps: int = 2000,
              batch: int = 8192, seeds: int = 2, hidden: int = 512,
              device='cpu'):
    """토큰 특징으로 그 칸의 클래스를 맞히는 분류기 mIoU 의 (평균, 표준편차).

    z-score(표준편차 하한 1e-4), AdamW(1e-3, wd 1e-2), cosine. kind='mlp' 는
    Linear→GELU→Linear(hidden), 'linear' 는 Linear 하나. enc_diag2 probe 와 같음.
    """
    dev = torch.device(device)
    yt = yt.to(dev)
    yv = yv.to(dev)
    nc = int(max(int(yt.max()), int(yv.max())) + 1)
    nc = max(nc, NC_DEFAULT)
    res = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        X = Xt.to(dev)
        Xe = Xv.to(dev)
        mu = X.float().mean(0)
        sd = X.float().std(0).clamp_min(1e-4)
        d = X.shape[1]
        if kind == 'linear':
            clf = nn.Linear(d, nc).to(dev)
        else:
            clf = nn.Sequential(nn.Linear(d, hidden), nn.GELU(),
                                nn.Linear(hidden, nc)).to(dev)
        op = torch.optim.AdamW(clf.parameters(), 1e-3, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps)
        with torch.enable_grad():
            for _ in range(steps):
                ix = torch.randint(len(X), (batch,), device=dev)
                loss = F.cross_entropy(clf((X[ix].float() - mu) / sd), yt[ix])
                op.zero_grad()
                loss.backward()
                op.step()
                sch.step()
        with torch.no_grad():
            p = torch.cat([clf((c.float() - mu) / sd).argmax(1) for c in Xe.split(65536)])
        conf = np.zeros((NC_DEFAULT, NC_DEFAULT), np.int64)
        add_conf(conf, yv, p)
        res.append(miou_from_conf(conf))
    return float(np.mean(res)), float(np.std(res))


# ── MUSES 조건 파싱 / 겹 나누기 ──────────────────────────────────────────────
def cond_of(path: str):
    """MUSES 경로 …/<weather>/<day|night>/<파일> 에서 (weather, tod) 를 읽는다."""
    parts = str(path).replace('\\', '/').split('/')
    for i in range(len(parts) - 1):
        if parts[i] in _WEATHER and parts[i + 1] in _TOD:
            return parts[i], parts[i + 1]
    raise ValueError(f"MUSES 조건을 경로에서 읽지 못했다: {path}")


def _cells(files):
    """파일을 조건 8칸(weather×tod)으로 묶어 정렬된 (cond, [파일]) 목록으로 돌려준다."""
    cells = {}
    for f in files:
        cells.setdefault(cond_of(f), []).append(f)
    return [(cond, sorted(cells[cond])) for cond in sorted(cells)]


def make_folds(files, k: int = 5, seed: int = 0):
    """영상별 겹 번호 리스트(files 순서). 조건 칸마다 이름 순 정렬 후 섞어 i%k 로 배정한다."""
    fold_of = {}
    for _cond, fs in _cells(files):
        fs = list(fs)
        random.Random(seed).shuffle(fs)
        for i, f in enumerate(fs):
            fold_of[f] = i % k
    return [fold_of[f] for f in files]


def null_partner(files, seed: int = 0):
    """영상 i 의 대조 짝(index) 리스트. 같은 조건 칸에서 섞은 순서의 다음 영상.

    칸에 영상이 하나뿐이면 예외. 반환값 partner[i] = files 안의 짝 인덱스.
    """
    idx_of = {f: i for i, f in enumerate(files)}
    partner = [None] * len(files)
    for cond, fs in _cells(files):
        fs = list(fs)
        if len(fs) < 2:
            raise ValueError(f"조건 칸 {cond} 에 영상이 하나뿐이라 대조 짝을 만들 수 없다.")
        random.Random(seed).shuffle(fs)
        for j, f in enumerate(fs):
            nxt = fs[(j + 1) % len(fs)]
            partner[idx_of[f]] = idx_of[nxt]
    return partner


# ── 공통 기준 특징 ───────────────────────────────────────────────────────────
def raw_tokens(x: torch.Tensor, patch: int = 16) -> torch.Tensor:
    """x(1,3,H,W) 의 원본 화소 토큰: pixel_unshuffle(x, patch) → (N, 3*patch*patch).

    pixel_unshuffle 는 배치 축을 유지하므로 x(1,3,H,W) 를 그대로 넣고 [0] 로 배치를
    벗긴다. x[0] 를 넣으면 3 채널을 배치로 오인해 한 채널만 남는다(수정 전 버그).
    """
    return F.pixel_unshuffle(x, patch)[0].flatten(1).T.float()


def pos_tokens(h: int, w: int, device='cpu') -> torch.Tensor:
    """h×w 격자의 정규화 좌표 2개 → (h*w, 2). 토큰 위치 기준."""
    ys = torch.linspace(0, 1, h, device=device)
    xs = torch.linspace(0, 1, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([gy.flatten(), gx.flatten()], 1).float()
