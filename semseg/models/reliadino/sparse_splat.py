"""[DRN-261228-02] SPARSE_SPLAT — 희소 센서의 "가까운 점 우선 모으기" 학습 층.

LiDAR 같은 희소 센서는 카메라 평면에 투영한 3채널 지도로 들어오는데, 한 창
안에 점이 여럿 겹치면 멀리 있는 점이 가까운 점을 가린다. 손 규칙("창 안에서
가까운 점을 남긴다")이 4센서 점수를 올렸기에, 그 연산을 데이터 전처리가 아니라
모델 안의 학습 층으로 옮긴다. 층은 센서 지도 (B,3,H,W) 를 받아 같은 크기의
지도를 돌려준다. 화소마다 K×K 창을 보고, 창 안 유효 점을 거리 열쇠(key, 작을수록
가깝다)로 가중한 질량 보존 평균으로 모은다. β 가 크면 창 안에서 key 가 가장 작은
점(가장 가까운 점)의 세 채널 값이 그대로 나오고, β=0 이면 창 안 유효 점의 평균이
된다.

[DRN-261230-01] 센서별 설정: `kernel`·`key_ch`·`beta_init` 은 스칼라(모든 대상
센서 공통) 또는 `{센서 인덱스(int): 값}` dict 를 받는다. dict 에 없는 센서는
기본값(kernel 5, key_ch 0, beta_init 300.0)을 쓴다. 그래서 LiDAR 는 넓은 창·거리
항을 쓰고 event 는 좁은 창·거리 항 없음처럼, 센서마다 창 크기·거리 채널의 유무·β
초기값을 따로 줄 수 있다. 센서별 값은 `self.kernels`·`self.key_chs`·
`self.beta_inits`(각각 `{int: 값}`)에 둔다.

`key_ch` 가 `None` 인 센서는 거리 열쇠가 없다(예: event 는 거리 채널이 없다). 그
센서는 "가까운 점 우선" 항(`-β·key`)을 쓰지 않는다. `learn=False` 면 logit=0 →
창 안 유효 점의 균일 평균이고, `learn=True` 여도 그 센서의 `log_beta` 는 만들지
않는다(logit = `score(x)` 뿐, 초기값에서는 score=0 이라 역시 균일 평균).

off 계약: 모듈을 아예 만들지 않으면(ReliaDINO 가 sparse_splat=None 으로 받으면)
입력 지도는 그대로 흘러 baseline 과 byte-동일하다.

learn=False 계약: Parameter·buffer 를 하나도 만들지 않는다 — `state_dict()` 가 비어
있고 생성 중 RNG 도 쓰지 않는다. β 는 상수 beta_init, 창 가중은 균일, 점수 가지는
없다. 그래서 같은 시드의 baseline 과 state_dict 가 완전히 같은 채로 forward 만
"가까운 점 우선"으로 바뀐다.

learn=True: 센서마다 거리 민감도 log_beta(key_ch 가 None 이 아닌 센서만)·창 모양
kernel_logit·점수 보정 가지 score(0 초기화) 를 학습한다. 초기값에서는(kernel_logit=0
→ 균일 창, score=0) learn=False 와 수치가 같다.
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
    그대로 돌려준다. kernel: 창 변(1 이상 홀수). key_ch: 거리 열쇠 채널(0~2) 또는
    None(거리 항 없음). beta_init: 거리 민감도 초기값(0 이상). kernel·key_ch·
    beta_init 은 스칼라(모든 센서 공통) 또는 `{센서 인덱스: 값}` dict. learn: True 면
    센서별 파라미터를 학습한다. beta_max: 학습 중 β 상한.
    """

    def __init__(self, modal_indices: Sequence[int], kernel=5,
                 key_ch=0, beta_init=300.0, learn: bool = True,
                 beta_max: float = 1200.0):
        super().__init__()
        self.modal_indices = tuple(sorted({int(i) for i in modal_indices}))
        self.learn = bool(learn)
        self.beta_max = float(beta_max)

        # 스칼라 설정 ↔ dict 설정 판별: 셋 중 하나라도 dict 면 dict 설정.
        self._dict_cfg = (isinstance(kernel, dict) or isinstance(key_ch, dict)
                          or isinstance(beta_init, dict))

        # 센서별 값으로 전개하며 검증한다(dict 에 없는 센서는 기본값).
        self.kernels: dict = {}
        self.key_chs: dict = {}
        self.beta_inits: dict = {}
        for i in self.modal_indices:
            k = kernel.get(i, 5) if isinstance(kernel, dict) else kernel
            kc = key_ch.get(i, 0) if isinstance(key_ch, dict) else key_ch
            bi = beta_init.get(i, 300.0) if isinstance(beta_init, dict) else beta_init
            k = int(k)
            if k < 1 or k % 2 == 0:
                raise ValueError(
                    f"[SPARSE-SPLAT] 센서 {i} 의 kernel={k} 은 1 이상의 홀수여야 한다.")
            if kc is not None:
                kc = int(kc)
                if kc < 0 or kc > 2:
                    raise ValueError(
                        f"[SPARSE-SPLAT] 센서 {i} 의 key_ch={kc} 는 0~2 또는 None 이어야 한다.")
            bi = float(bi)
            if bi < 0:
                raise ValueError(
                    f"[SPARSE-SPLAT] 센서 {i} 의 beta_init={bi} 은 0 이상이어야 한다.")
            self.kernels[i] = k
            self.key_chs[i] = kc
            self.beta_inits[i] = bi

        # 기존 속성(다른 코드가 읽을 수 있어 지우지 않는다): 스칼라 설정이면 그 값,
        # dict 설정이면 None.
        if self._dict_cfg:
            self.kernel = None
            self.key_ch = None
            self.beta_init = None
        else:
            self.kernel = int(kernel)
            self.key_ch = None if key_ch is None else int(key_ch)
            self.beta_init = float(beta_init)

        if self.learn:
            self.log_beta = nn.ParameterDict()
            self.kernel_logit = nn.ParameterDict()
            self.score = nn.ModuleDict()
            for i in self.modal_indices:
                s = str(i)
                K = self.kernels[i]
                # key_ch 가 None 인 센서는 거리 항이 없어 log_beta 를 만들지 않는다.
                if self.key_chs[i] is not None:
                    self.log_beta[s] = nn.Parameter(
                        torch.full((1,), math.log(max(self.beta_inits[i], 1e-3))))
                self.kernel_logit[s] = nn.Parameter(torch.zeros(K * K))
                sc = nn.Sequential(nn.Conv2d(3, 8, 1), nn.GELU(), nn.Conv2d(8, 1, 1))
                nn.init.zeros_(sc[-1].weight)
                nn.init.zeros_(sc[-1].bias)
                self.score[s] = sc
        # learn=False: Parameter·buffer·RNG 를 전혀 만들지 않는다(state_dict 비어 있음).

    # ── forward ───────────────────────────────────────────────────────────
    def forward(self, x_list):
        out = list(x_list)
        for i in self.modal_indices:
            x = x_list[i]
            s = str(i)
            K = self.kernels[i]
            kc = self.key_chs[i]
            with torch.autocast(device_type=x.device.type, enabled=False):
                x64 = x.double()
                valid = (x64.abs().amax(1, keepdim=True) > 1e-6).double()    # (B,1,H,W)
                if kc is not None:
                    key = x64[:, kc:kc + 1]                                   # 가까움 열쇠
                    if self.learn:
                        beta = torch.exp(self.log_beta[s]).clamp(max=self.beta_max).double()
                    else:
                        beta = torch.as_tensor(self.beta_inits[i], dtype=torch.float64,
                                               device=x.device)
                    logit = -beta * key
                else:
                    # 거리 항 없음: 균일(learn=False) 또는 점수 가지뿐(learn=True).
                    logit = torch.zeros_like(valid)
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
            if self._dict_cfg:
                return {i: {'beta': (None if self.key_chs[i] is None
                                     else float(self.beta_inits[i]))}
                        for i in self.modal_indices}
            return {'beta': float(self.beta_init)}
        out = {}
        for i in self.modal_indices:
            s = str(i)
            K = self.kernels[i]
            kl = self.kernel_logit[s].detach()
            k = torch.exp(kl - kl.max())
            k = (k / k.sum()).view(K, K)
            last_conv = self.score[s][-1]
            if self.key_chs[i] is None:
                beta = None
            else:
                beta = float(torch.exp(self.log_beta[s]).clamp(max=self.beta_max).item())
            out[i] = {
                'beta': beta,
                'kernel_center': float(k[K // 2, K // 2]),
                'kernel_min': float(k.min()),
                'score_w_norm': float(last_conv.weight.detach().norm()),
            }
        return out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
