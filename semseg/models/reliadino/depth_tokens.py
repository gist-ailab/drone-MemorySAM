"""[DRN-261229-01] 깊이별 토큰 융합 입력 — 희소 센서의 얕은 블록 토큰을 융합까지 가져간다.

융합 · 라우터 · 쿼리 헤드는 센서마다 마지막 블록(24) 토큰만 읽고, 얕은 블록(탭)은 센서 합으로
FPN 에만 더해진다. 희소 센서의 칸 안 정보(4x4 하위 칸의 점 유무 · 값)는 블록 3~6 에서 가장 잘
복원되고 블록 24 에서 크게 준다(2026-12-25 실측, NAS analysis_logs/sensor_info_loss_20261225).
이 모듈은 지정한 센서의 탭 토큰을 그 센서의 마지막 토큰에 저랭크 잔차로 더해 융합 입력을 만든다.
백본은 동결 그대로이고, 새 인코더도 없다(읽는 것은 이미 계산된 탭이다).

마지막 투영 weight·bias 가 0 초기화라 켠 직후 출력은 끈 모델과 같다(스칼라 게이트 없음).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthTokenMixer(nn.Module):
    """(센서, 읽는 자리 q)마다 LayerNorm → Linear(rank) → GELU → Linear(embed) 잔차.

    slots: 탭 목록 안의 인덱스들. 중복을 허용한다 — 대조 팔은 마지막 블록을 같은 수만큼
    읽어([3, 3]) 파라미터 수와 계산을 같게 두고 "얕은 블록을 읽는가"만 바꾼다.
    """

    def __init__(self, embed_dim: int, modal_indices: Sequence[int],
                 slots: Sequence[int], rank: int = 128):
        super().__init__()
        self.modal_indices = tuple(int(i) for i in modal_indices)
        self.slots = tuple(int(s) for s in slots)
        self.ln = nn.ModuleDict()
        self.down = nn.ModuleDict()
        self.up = nn.ModuleDict()
        for i in self.modal_indices:
            for q in range(len(self.slots)):
                k = f'{i}_{q}'
                self.ln[k] = nn.LayerNorm(embed_dim)
                self.down[k] = nn.Linear(embed_dim, rank)
                self.up[k] = nn.Linear(rank, embed_dim)
                nn.init.zeros_(self.up[k].weight)
                nn.init.zeros_(self.up[k].bias)
        self.stash = False                       # 진단: 잔차 RMS / 토큰 RMS 를 남긴다
        self._last_ratio: Dict[int, torch.Tensor] = {}
        self._skip = False                       # 분석 토글(module_ablation depth_tokens_off)

    def applies_to(self, i: int) -> bool:
        return int(i) in self.modal_indices

    def forward(self, feat: torch.Tensor, taps: List[torch.Tensor], i: int) -> torch.Tensor:
        """feat (B,C,h,w), taps = 그 센서의 탭 맵 목록. 대상이 아니면 feat 그대로."""
        if self._skip or not self.applies_to(i):
            return feat
        res = None
        for q, s in enumerate(self.slots):
            k = f'{int(i)}_{q}'
            t = taps[s].permute(0, 2, 3, 1)
            r = self.up[k](F.gelu(self.down[k](self.ln[k](t))))
            res = r if res is None else res + r
        res = res.permute(0, 3, 1, 2).to(feat.dtype)
        if self.stash:
            with torch.no_grad():
                self._last_ratio[int(i)] = (res.float().pow(2).mean().sqrt()
                                            / feat.float().pow(2).mean().sqrt().clamp_min(1e-12))
        return feat + res

    @torch.no_grad()
    def stats(self) -> Dict[int, Dict[str, float]]:
        """센서별 마지막 forward 의 잔차 비율과 up weight 노름(epoch 로그용)."""
        out = {}
        for i in self.modal_indices:
            n = sum(float(self.up[f'{i}_{q}'].weight.float().pow(2).sum())
                    for q in range(len(self.slots))) ** 0.5
            r = self._last_ratio.get(i)
            out[i] = {'ratio': float(r) if r is not None else float('nan'), 'upnorm': n}
        return out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
