"""[DRN-261228-02] SPARSE_SPLAT — 희소 센서의 "가까운 점 우선 모으기" 학습 층.

LiDAR 같은 희소 센서는 카메라 평면에 투영한 3채널 지도로 들어오는데, 한 창
안에 점이 여럿 겹치면 멀리 있는 점이 가까운 점을 가린다. 손 규칙("창 안에서
가까운 점을 남긴다")이 4센서 점수를 올렸기에, 그 연산을 데이터 전처리가 아니라
모델 안의 학습 층으로 옮긴다. 층은 센서 지도 (B,3,H,W) 를 받아 같은 크기의
지도를 돌려준다. 화소마다 K×K 창을 보고, 창 안 유효 점을 거리 열쇠(key, 작을수록
가깝다)로 가중한 질량 보존 평균으로 모은다. β 가 크면 창 안에서 key 가 가장 작은
점(가장 가까운 점)의 세 채널 값이 그대로 나오고, β=0 이면 창 안 유효 점의 평균이
된다.

off 계약: 모듈을 아예 만들지 않으면(ReliaDINO 가 sparse_splat=None 으로 받으면)
입력 지도는 그대로 흘러 baseline 과 byte-동일하다.

learn=False 계약: Parameter·buffer 를 하나도 만들지 않는다 — `state_dict()` 가 비어
있고 생성 중 RNG 도 쓰지 않는다. β 는 상수 beta_init, 창 가중은 균일, 점수 가지는
없다. 그래서 같은 시드의 baseline 과 state_dict 가 완전히 같은 채로 forward 만
"가까운 점 우선"으로 바뀐다.

learn=True: 센서마다 거리 민감도 log_beta·창 모양 kernel_logit·점수 보정 가지
score(0 초기화) 를 학습한다. 초기값에서는(kernel_logit=0 → 균일 창, score=0)
learn=False 와 수치가 같다.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseSplat(nn.Module):
    """희소 센서 지도를 창 안에서 가까운 점 우선으로 모으는 층.

    modal_indices: 대상 센서 인덱스들. 나머지 센서는 forward 에서 같은 텐서 객체로
    그대로 돌려준다. kernel: 창 변(1 이상 홀수). key_ch: 거리 열쇠 채널(0~2).
    beta_init: 거리 민감도 초기값(0 이상). learn: True 면 센서별 파라미터를 학습한다.
    beta_max: 학습 중 β 상한.
    """

    def __init__(self, modal_indices: Sequence[int], kernel: int = 5,
                 key_ch: int = 0, beta_init: float = 300.0, learn: bool = True,
                 beta_max: float = 1200.0):
        super().__init__()
        kernel = int(kernel)
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"[SPARSE-SPLAT] kernel={kernel} 은 1 이상의 홀수여야 한다.")
        beta_init = float(beta_init)
        if beta_init < 0:
            raise ValueError(f"[SPARSE-SPLAT] beta_init={beta_init} 은 0 이상이어야 한다.")
        key_ch = int(key_ch)
        if key_ch < 0 or key_ch > 2:
            raise ValueError(f"[SPARSE-SPLAT] key_ch={key_ch} 는 0~2 여야 한다.")
        self.modal_indices = tuple(sorted({int(i) for i in modal_indices}))
        self.kernel = kernel
        self.key_ch = key_ch
        self.beta_init = beta_init
        self.learn = bool(learn)
        self.beta_max = float(beta_max)

        if self.learn:
            K = kernel
            self.log_beta = nn.ParameterDict()
            self.kernel_logit = nn.ParameterDict()
            self.score = nn.ModuleDict()
            for i in self.modal_indices:
                s = str(i)
                self.log_beta[s] = nn.Parameter(
                    torch.full((1,), math.log(max(beta_init, 1e-3))))
                self.kernel_logit[s] = nn.Parameter(torch.zeros(K * K))
                sc = nn.Sequential(nn.Conv2d(3, 8, 1), nn.GELU(), nn.Conv2d(8, 1, 1))
                nn.init.zeros_(sc[-1].weight)
                nn.init.zeros_(sc[-1].bias)
                self.score[s] = sc
        # learn=False: Parameter·buffer·RNG 를 전혀 만들지 않는다(state_dict 비어 있음).

    # ── forward ───────────────────────────────────────────────────────────
    def forward(self, x_list):
        out = list(x_list)
        K = self.kernel
        for i in self.modal_indices:
            x = x_list[i]
            s = str(i)
            with torch.autocast(device_type=x.device.type, enabled=False):
                x64 = x.double()
                valid = (x64.abs().amax(1, keepdim=True) > 1e-6).double()    # (B,1,H,W)
                key = x64[:, self.key_ch:self.key_ch + 1]                    # 가까움 열쇠
                if self.learn:
                    beta = torch.exp(self.log_beta[s]).clamp(max=self.beta_max).double()
                else:
                    beta = torch.as_tensor(self.beta_init, dtype=torch.float64,
                                           device=x.device)
                logit = -beta * key
                if self.learn:
                    logit = logit + self.score[s](x.float()).double()
                logit = logit.clamp(min=-650.0, max=30.0)
                w = valid * torch.exp(logit)                                # (B,1,H,W)
                if self.learn:
                    kl = self.kernel_logit[s].double()
                    kern = torch.exp(kl - kl.max()).view(1, 1, K, K)
                else:
                    kern = torch.ones(1, 1, K, K, dtype=torch.float64, device=x.device)
                num = F.conv2d(w * x64, kern.expand(3, 1, K, K),
                               padding=K // 2, groups=3)
                den = F.conv2d(w, kern, padding=K // 2)
                res = torch.where(den > 1e-290, num / den.clamp_min(1e-300),
                                  torch.zeros_like(num))
            out[i] = res.to(x.dtype)
        return out

    # ── 진단 ──────────────────────────────────────────────────────────────
    def stats(self) -> dict:
        if not self.learn:
            return {'beta': float(self.beta_init)}
        K = self.kernel
        out = {}
        for i in self.modal_indices:
            s = str(i)
            beta = float(torch.exp(self.log_beta[s]).clamp(max=self.beta_max).item())
            kl = self.kernel_logit[s].detach()
            k = torch.exp(kl - kl.max())
            k = (k / k.sum()).view(K, K)
            last_conv = self.score[s][-1]
            out[i] = {
                'beta': beta,
                'kernel_center': float(k[K // 2, K // 2]),
                'kernel_min': float(k.min()),
                'score_w_norm': float(last_conv.weight.detach().norm()),
            }
        return out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
