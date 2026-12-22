"""[DRN-261222-02] 희소 센서 입력 진단 — 전용 희소 인코더 + 토큰 주입.

희소 센서(LiDAR·event·radar)는 카메라 평면에 투영한 3채널 지도로 들어오는데
유효 화소가 6~23% 뿐이다. 동결 ViT 의 patch_embed 는 희소 점을 빈 화소와 섞어
약화시킨다. 여기서는 유효 점만 쓰는 작은 인코더로 패치 격자 토큰을 만들어, 그
센서 흐름의 지정한 탭 블록 출력(패치 토큰)에 **0 초기화 가산 잔차**로 더한다.

off(모듈 미생성)면 인코더 경로는 baseline 과 byte-동일하고, 켜도 gamma=0 초기값
이라 학습 첫 스텝의 출력은 주입 없는 것과 같다(스모크 B1).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SparseEncoder(nn.Module):
    """센서 하나용 희소 인코더. (B,3,H,W) 정규화 센서 지도 → (B,enc_dim,h,w) 토큰.

    유효 점(|v|>0 인 화소)만 질량 보존 평균으로 모아, 빈 화소가 값을 희석하지
    않도록 한다. 전체 stride 16 (avg/max pool 4 + body stride 2 두 번)."""

    def __init__(self, hidden: int = 32, enc_dim: int = 256):
        super().__init__()
        self.point = nn.Conv2d(4, hidden, 1)
        self.body = nn.Sequential(
            nn.Conv2d(2 * hidden + 1, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(128, enc_dim, 3, stride=2, padding=1), nn.GELU())

    def forward(self, x: torch.Tensor, hw) -> torch.Tensor:
        valid = (x.abs().amax(1, keepdim=True) > 1e-6).to(x.dtype)
        f0 = F.gelu(self.point(torch.cat([x, valid], 1))) * valid     # 빈 화소는 0
        den = F.avg_pool2d(valid, 4)
        f1 = F.avg_pool2d(f0, 4) / den.clamp_min(1e-6)                # 유효 화소 정규화 평균
        m1 = F.max_pool2d(f0, 4)
        t = self.body(torch.cat([f1, m1, den], 1))                   # stride 16
        if t.shape[-2:] != tuple(hw):
            t = F.adaptive_avg_pool2d(t, hw)
        return t                                                     # (B, enc_dim, h, w)


class SparseSensorInjector(nn.Module):
    """희소 센서 토큰을 지정한 탭 슬롯의 ViT 패치 토큰에 0 초기화 잔차로 주입한다.

    modal_indices: 주입할 센서 인덱스들. slots: 주입할 탭 슬롯 인덱스들(0부터).
    센서마다 인코더 하나, (센서, 슬롯)마다 LayerNorm·Linear·gamma(0 초기화) 하나.
    """

    def __init__(self, embed_dim: int, modal_indices: Sequence[int],
                 slots: Sequence[int], hidden: int = 32, enc_dim: int = 256):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.enc_dim = int(enc_dim)
        self.modal_indices = tuple(sorted({int(i) for i in modal_indices}))
        self.slots = tuple(sorted({int(s) for s in slots}))
        self.encoders = nn.ModuleDict(
            {str(i): _SparseEncoder(hidden, enc_dim) for i in self.modal_indices})
        self.norms = nn.ModuleDict()
        self.projs = nn.ModuleDict()
        self.gammas = nn.ParameterDict()
        for i in self.modal_indices:
            for s in self.slots:
                key = f'{i}_{s}'
                self.norms[key] = nn.LayerNorm(enc_dim)
                self.projs[key] = nn.Linear(enc_dim, embed_dim)
                self.gammas[key] = nn.Parameter(torch.zeros(embed_dim))

    def applies_to(self, modality_idx: int) -> bool:
        return int(modality_idx) in self.modal_indices

    def encode(self, x: torch.Tensor, modality_idx: int, hw) -> torch.Tensor:
        """센서 지도 → (B, enc_dim, h, w). 혼합 정밀도에서도 나눗셈을 float32 로 한다."""
        enc = self.encoders[str(int(modality_idx))]
        in_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            t = enc(x.float(), hw)
        return t.to(in_dtype)

    def inject(self, X: torch.Tensor, modality_idx: int, slot: int,
               T: torch.Tensor) -> torch.Tensor:
        """X (B,C,h,w) 패치 토큰 맵 + gamma·proj(norm(T)). (modality, slot) 미등록이면 X 그대로."""
        key = f'{int(modality_idx)}_{int(slot)}'
        if key not in self.projs:
            return X
        norm, proj, gamma = self.norms[key], self.projs[key], self.gammas[key]
        Tc = T.permute(0, 2, 3, 1)             # (B,h,w,enc_dim) 채널 마지막
        d = proj(norm(Tc)).permute(0, 3, 1, 2)  # (B,embed_dim,h,w) 채널 우선
        return X + gamma.view(1, -1, 1, 1) * d

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
