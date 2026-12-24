"""P34-ReliaDINO fusion — ReliabilityGatedFusion.

Memory-attention generalization (card A): each modality's tokens cross-attend
over the concatenation of the OTHER modalities' tokens (SAM2 memory attention
with "frames" = modalities, freed from the SAM2 dependency), with an RBMA-v2
pre-softmax additive bias, followed by a competence gate on the output fusion.

Signals — empirical constraints honored (P32/P33 analysis, do not "fix" these):
  1. The FUSION GATE uses calibrated self-entropy reliability (rel_cal), NEVER
     corr_veto: corr_veto mis-ranks dead modalities high (it rewards agreeing
     with consensus in easy regions — P33 docstring, doc 24/25).
  2. corroboration/consistency is a SECONDARY additive attention-bias term only
     (λ2·B_cons). P32 lesson: a soft pre-softmax bias alone does not change
     decisions — the gate is where signals must act; the bias is kept as the
     RBMA mechanism heritage + paper ablation axis.
  3. The veto floor (training-free) uses corr_veto only to CAP the gate of
     modalities that are both self-unconfident and consensus-contradicted
     (P33-v2 M3: "training-free hard floor ... 게이트 밖에 유지").

Ported math (kept numerically identical to the validated SAM2-side code):
  - calibrated self-entropy rel  <- LoRA_Sam_P33._stash_comp_rel
  - Bhattacharyya leave-one-out corroboration + veto blend
                                 <- LoRA_Sam_P32._compute_bias_source
  - correctness-contrastive calibration loss (+ per-modal AUROC stash)
                                 <- LoRA_Sam_P31._calibration_loss
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import p44 as P44
from .quality_head import QualityHead, quality_loss   # [P54-QAF] import 만(수정 금지)

EPS = 1e-6


def ce_ignore255(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """F.cross_entropy(ignore_index=255) 와 같다. 유효 화소가 하나도 없을 때만 값이 다르다.

    [DRN-261223-01 2026-12-24] 줄인 GT 에 유효 칸이 없으면 F.cross_entropy 는 0/0 = nan 을
    돌려준다. 기울기는 원래도 0 이라 학습은 바뀌지 않지만, epoch 누적 평균으로 찍는 Loss 가
    그 epoch 끝까지 nan 으로 보여 고장으로 오인된다. 값 0(기울기 0)으로 바꾼다.
    """
    if bool((target != 255).any()):
        return F.cross_entropy(logits, target, ignore_index=255)
    return logits.sum() * 0.0


class AuxDecoder(nn.Module):
    """Light per-modality conv decoder at token resolution (stride 16).

    Provides (a) the per-modal posterior for all reliability signals and
    (b) an auxiliary CE path that keeps each modality's branch honest
    (prerequisite for calibration — P31 Seg-A lineage).
    """

    def __init__(self, dim: int, num_classes: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_classes, 1),
        )

    def forward(self, x):
        return self.net(x)


class PerClassRouter(nn.Module):
    """[P36] Per-class reliability-anchored modality router — port of the P31
    ReliabilityAnchoredRouter mechanism (sam_lola_utils.py), the only large-
    contribution module in the SAM2 lineage. No SAM2 imports.

        w_i = softmax_over_modalities( zero_init_head(feat_i) + λ_anchor · rel_cal_i )

    producing per-class per-pixel weights (m, B, num_classes, h, w). The zero-init
    last conv makes routing purely reliability-driven at start (collapse-safe —
    the documented P10–P27 'gate 상수수렴' fix), then learns per-class ratios
    end-to-end. Motivation: the scalar competence gate anti-selects per class
    (measured night RoadLine: competence img .798 / depth .001, gate depth .432);
    a per-CLASS router lets each class pick the modality that sees it.

    reg_mode 'decisive' (P31): reward = batch-marginal mixing entropy − per-pixel
    mixing entropy → commit locally, stay diverse globally. Returned as a REWARD
    (caller negates into a loss). 'diversity' = per-pixel entropy (P30 legacy).
    Stashes `self._last_w_mean` (per-modality mean weight, (m,) cpu tensor)."""

    def __init__(self, dim: int, num_classes: int, num_modalities: int,
                 anchor_lambda: float = 1.0, hidden: int = 64,
                 reg_mode: str = 'decisive'):
        super().__init__()
        self.m = num_modalities
        self.num_classes = num_classes
        self.anchor_lambda = anchor_lambda
        self.reg_mode = reg_mode
        self._last_w_mean = None
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.ReLU(inplace=True),
                          nn.Conv2d(hidden, num_classes, 1))
            for _ in range(num_modalities)])
        for h in self.heads:            # zero-init last conv → reliability-driven start
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)

    def forward(self, feats: List[torch.Tensor], rel_cal: torch.Tensor,
                presence: Optional[torch.Tensor] = None):
        """feats: m x (B, dim, h, w) PRE-fusion features; rel_cal: (m, B, 1, h, w)
        calibrated self-entropy reliability (detached by the caller).
        presence: [P44-V1] (m,B,1,h,w) 결정론적 데이터 존재 마스크 (None이면 미적용).
        Returns (w: (m, B, num_classes, h, w), reward: scalar)."""
        logits = torch.stack(
            [self.heads[i](feats[i]).float() for i in range(self.m)], dim=0)
        logits = logits + self.anchor_lambda * rel_cal      # broadcast over classes
        w = F.softmax(logits, dim=0)                        # over modalities
        if presence is not None:
            # [P44-V1] 데이터가 없는 모달에는 라우팅 0 — 정규화는 present 모달 위에서.
            # (학습 파라미터 0. 반증된 '학습형 품질 게이트'와 무관 — 부재는 추정이 아니다.)
            w = P44.renormalize_over_present(w, presence)
        ent_pix = -(w * (w + 1e-8).log()).sum(dim=0).mean()
        if self.reg_mode == 'decisive':
            w_bar = w.mean(dim=(1, 3, 4))                   # (m, K) marginal
            ent_bar = -(w_bar * (w_bar + 1e-8).log()).sum(dim=0).mean()
            reward = ent_bar - ent_pix
        else:                                               # 'diversity' (legacy)
            reward = ent_pix
        self._last_w_mean = w.detach().float().mean(dim=(1, 2, 3, 4)).cpu()
        return w, reward


class CEFRHead(nn.Module):
    """[P37a] CEFR-Head + CA2-NoText anchor — class-expected fusion routing
    over POST-attention fused tokens (NOT the pre-fusion feats PerClassRouter
    uses), producing a second fused map that is blended with the P36
    gate_fused at feature level (the cheap equivalent of a second head pass):

        A_{i,k}(s)  = λ1·rel_cal_i(s) + λ2(t)·log p̂_i(k|s)     (CA2, no CLIP)
        w_{i,k}(s)  = softmax_over_modalities( head_i(fused_i)_k(s) + A_{i,k}(s) )
        w̄_i(s)     = Σ_k q_k(s)·w_{i,k}(s)                    (class-expected)
        fused'(s)   = Σ_i w̄_i(s)·fused_i(s)
        fused_final = (1−σ(a))·gate_fused + σ(a)·fused'        (a init −4)

    q = pass-1 posterior softmax(logits1), DETACHED and avg-pooled to the
    stride-16 grid (the model computes it — fusion never sees the seg head).
    p̂_i = calibrated per-modal aux posterior (detached, log clamped ≥ −14).
    λ2(t) warms up linearly 0→lambda2_target over lambda2_warmup_ep epochs;
    the epoch arrives via model._current_epoch — the exact mechanism the
    trainer already uses for modal_dropout (train_reliadino.py sets
    `_core._current_epoch = epoch` every epoch, no trainer change needed).

    Anti-collapse (all mandatory, P10–P27 'gate 상수수렴' lineage):
      - zero-init head last conv → anchor-driven routing at start
      - q detached → no gradient into pass-1 logits
      - decisive-entropy reg on w̄ (P31 form, negated reward)
      - AECF-style hinge floor on the BATCH-MARGINAL mixing entropy of w̄
        (penalize only when it drops below entropy_floor — never push uniform)
      - σ(a init −4) ≈ 0.018 → byte-near P36 output at start
    λ1 is a learnable scalar (grads via the softmax); λ2 is scheduled, not
    learned. Stashes `_last_w_mean` ((m,) cpu) and `_last_sigma_a` for the
    trainer's p37/cefr_w_* / p37/cefr_sigma_a logging."""

    def __init__(self, dim: int, num_classes: int, num_modalities: int,
                 hidden: int = 64, morph_init: float = -4.0,
                 anchor_posterior: bool = True, lambda1: float = 1.0,
                 lambda2_target: float = 0.5, lambda2_warmup_ep: int = 10,
                 reg_lambda: float = 0.01, entropy_floor: float = 0.5,
                 hinge_reg: float = 1.0):
        super().__init__()
        self.m = num_modalities
        self.num_classes = num_classes
        self.anchor_posterior = anchor_posterior
        self.lambda2_target = float(lambda2_target)
        self.lambda2_warmup_ep = int(lambda2_warmup_ep)
        self.reg_lambda = reg_lambda
        self.entropy_floor = entropy_floor
        self.hinge_reg = hinge_reg
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.ReLU(inplace=True),
                          nn.Conv2d(hidden, num_classes, 1))
            for _ in range(num_modalities)])
        for h in self.heads:            # zero-init last conv → anchor-driven start
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)
        self.lam1 = nn.Parameter(torch.tensor(float(lambda1)))
        self.a = nn.Parameter(torch.tensor(float(morph_init)))   # blend morph scalar
        self._last_w_mean = None
        self._last_sigma_a = None
        # [analysis] eval 전용: per-class 라우팅 원본 w (m,B,K,h,w) — 분화 분석용
        self._last_cefr_w = None
        self._last_cefr_wbar = None

    def lambda2(self, epoch: int) -> float:
        """λ2(t): linear warmup 0→target over warmup_ep epochs (modal_dropout
        pattern: p * min(1, epoch/warmup_ep))."""
        if not self.anchor_posterior:
            return 0.0
        if self.lambda2_warmup_ep > 0:
            return self.lambda2_target * min(
                1.0, float(epoch) / self.lambda2_warmup_ep)
        return self.lambda2_target

    def forward(self, fused_tokens: List[torch.Tensor], rel_cal: torch.Tensor,
                log_post: Optional[torch.Tensor], q: torch.Tensor, epoch: int):
        """fused_tokens: m x (B, dim, h, w) POST-attention maps;
        rel_cal: (m,B,1,h,w) DETACHED calibrated reliability;
        log_post: (m,B,K,h,w) DETACHED clamped log p̂_i (None if anchor off);
        q: (B,K,h,w) DETACHED pass-1 posterior at stride 16.
        Returns (fused_p (B,dim,h,w), w_bar (m,B,1,h,w), reg loss or None)."""
        m = self.m
        z = torch.stack([self.heads[i](fused_tokens[i]).float()
                         for i in range(m)], dim=0)          # (m,B,K,h,w)
        A = self.lam1 * rel_cal                              # broadcast over K
        lam2 = self.lambda2(epoch)
        if log_post is not None and lam2 > 0:
            A = A + lam2 * log_post
        w = F.softmax(z + A, dim=0)                          # over modalities
        w_bar = (w * q.unsqueeze(0)).sum(dim=2, keepdim=True)  # (m,B,1,h,w)
        if not self.training:
            self._last_cefr_w = w.detach()
            self._last_cefr_wbar = w_bar.detach()
        fused_p = sum(w_bar[i] * fused_tokens[i] for i in range(m))
        self._last_w_mean = w_bar.detach().float().mean(dim=(1, 2, 3, 4)).cpu()
        self._last_sigma_a = float(torch.sigmoid(self.a.detach()))
        reg = None
        if self.training:
            ent_pix = -(w_bar * (w_bar + 1e-8).log()).sum(dim=0).mean()
            marg = w_bar.mean(dim=(1, 2, 3, 4))              # (m,) batch marginal
            ent_bar = -(marg * (marg + 1e-8).log()).sum()
            # decisive (P31): reward = ent_bar − ent_pix → negate into a loss
            reg = self.reg_lambda * (ent_pix - ent_bar)
            # AECF hinge floor: penalize ONLY below-floor batch-marginal entropy
            reg = reg + self.hinge_reg * F.relu(self.entropy_floor - ent_bar)
        return fused_p, w_bar, reg


class CrossModalAttentionLayer(nn.Module):
    """One pre-norm cross-attention + MLP block. Weights are shared across
    modalities (like SAM2 memory attention across frames); modality identity
    enters through the per-modality LoRA'd features and the additive bias."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, kv: torch.Tensor,
                key_bias: Optional[torch.Tensor],
                pair_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, Nq, C) queries; kv: (B, Nk, C); key_bias: (B, Nk) additive
        pre-softmax logit bias, broadcast over heads and queries (RBMA form).
        [P56-B] pair_bias: (B, h, Nq, Nk) or (B, 1, Nq, Nk) per-(query,key) logit
        bias (range-conditioned). If both are given they are summed into attn_mask.
        pair_bias=None → identical path to the pre-P56-B code (SDPA call form kept)."""
        B, Nq, C = x.shape
        h = self.num_heads
        q = self.q(self.norm_q(x)).reshape(B, Nq, h, C // h).transpose(1, 2)
        kvn = self.norm_kv(kv)
        k = self.k(kvn).reshape(B, -1, h, C // h).transpose(1, 2)
        v = self.v(kvn).reshape(B, -1, h, C // h).transpose(1, 2)
        attn_mask = None
        if key_bias is not None:
            # (B, Nk) -> (B, 1, 1, Nk): same bias for every head and query —
            # exactly the RBMA "per-memory-token additive logit bias" shape.
            attn_mask = key_bias[:, None, None, :].to(q.dtype)
        if pair_bias is not None:
            # [P56-B] (B, h|1, Nq, Nk) broadcasts over the (B,1,1,Nk) key bias.
            pb = pair_bias.to(q.dtype)
            attn_mask = pb if attn_mask is None else attn_mask + pb
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, Nq, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class XAttnTrunkLayer(nn.Module):
    """[A/B trunk] 대칭 모달간 cross-attention 1층 — 모달별 **개별** 프로젝션.

    GeminiFusion(2406.01210)식 inter-modal attention을 1/16 토큰 레벨로 축약한
    것. 위의 `CrossModalAttentionLayer`(융합 본체)와 달리 (a) 가중치를 모달 간
    공유하지 않고 (b) RBMA 바이어스를 받지 않는다 — 이 층은 P39-V1 트렁크
    (`ReliaDINO.trunk_exp`, gated-MLP)의 **대체 구현**이지 융합 본체의 변형이
    아니다. 통제 A/B의 대상이 트렁크 하나로 국한돼야 하므로 융합·인코더·헤드·
    손실은 전부 손대지 않는다.

    한 층에서 모달 m은 **나머지 모달들의 토큰을 concat**한 것을 K/V로 삼아
    cross-attn 하고, 이어서 FFN을 통과한다. 두 잔차 모두 LayerScale이 붙되
    **init 1.0** (= 평범한 잔차)이다. zero-init은 금지 — 원장 키1(소극 잔차로
    얹은 경로가 gradient를 못 받고 사장된 사고 4연속)의 재판이 된다.

    모달 갱신은 **동시**다: 한 층 안에서 모든 모달이 같은 입력 스냅샷을 보므로
    모달 순서에 따른 비대칭이 생기지 않는다(사양의 '대칭').
    """

    def __init__(self, dim: int, num_modalities: int, num_heads: int = 8,
                 mlp_ratio: float = 4.0, ls_init: float = 1.0):
        super().__init__()
        if num_modalities < 2:
            raise ValueError("XAttnTrunkLayer 는 모달 2개 이상에서만 정의된다 "
                             f"(got {num_modalities}) — 모달 간 cross-attn 이므로.")
        if dim % num_heads != 0:
            raise ValueError(f"dim({dim}) 이 num_heads({num_heads}) 로 나눠떨어져야 한다.")
        m = num_modalities
        self.m = m
        self.num_heads = num_heads
        self.norm_q = nn.ModuleList(nn.LayerNorm(dim) for _ in range(m))
        self.norm_kv = nn.ModuleList(nn.LayerNorm(dim) for _ in range(m))
        self.q = nn.ModuleList(nn.Linear(dim, dim) for _ in range(m))
        self.k = nn.ModuleList(nn.Linear(dim, dim) for _ in range(m))
        self.v = nn.ModuleList(nn.Linear(dim, dim) for _ in range(m))
        self.proj = nn.ModuleList(nn.Linear(dim, dim) for _ in range(m))
        self.norm2 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(m))
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
            for _ in range(m))
        # LayerScale (per-channel), init 1.0 = 평범한 잔차. 🔴 0으로 바꾸지 말 것.
        self.ls_attn = nn.Parameter(torch.full((m, dim), float(ls_init)))
        self.ls_mlp = nn.Parameter(torch.full((m, dim), float(ls_init)))

    def _attend(self, i: int, xq: torch.Tensor, xkv: torch.Tensor) -> torch.Tensor:
        B, Nq, C = xq.shape
        h = self.num_heads
        q = self.q[i](xq).reshape(B, Nq, h, C // h).transpose(1, 2)
        k = self.k[i](xkv).reshape(B, -1, h, C // h).transpose(1, 2)
        v = self.v[i](xkv).reshape(B, -1, h, C // h).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj[i](out.transpose(1, 2).reshape(B, Nq, C))

    def forward(self, tokens: List[torch.Tensor]) -> List[torch.Tensor]:
        """tokens: m x (B, N, C) -> 같은 shape 리스트."""
        m = self.m
        out = []
        for i in range(m):
            kv = torch.cat([tokens[j] for j in range(m) if j != i], dim=1)
            x = tokens[i]
            x = x + self.ls_attn[i] * self._attend(
                i, self.norm_q[i](x), self.norm_kv[i](kv))
            x = x + self.ls_mlp[i] * self.mlp[i](self.norm2[i](x))
            out.append(x)
        return out


class XAttnTrunk(nn.Module):
    """[A/B trunk] P39-V1 트렁크의 cross-attention 판 (`MODEL.FUSION.TRUNK: xattn`).

    현행(gated-MLP) 트렁크는 모달별 1×1 MLP의 게이트 잔차다:

        fused' = fused + Σ_m tanh(γ_m) · MLP_m(LN(f_m))

    이 클래스는 `MLP_m(LN(f_m))` 자리만 **모달 간 cross-attention 블록**으로
    바꾼다. 합산 방식(tanh(γ) 게이트, γ init 0.1)과 출력 shape (B,C,h,w)은
    현행과 **정확히 동일**하고 γ는 모델이 소유한다(`ReliaDINO.trunk_gamma` —
    트레이너의 p391/trunk_gamma_* 로깅이 두 모드에서 같은 뜻을 갖는다).
    즉 두 팔의 차이는 per-modal 변환 하나뿐 = 통제 A/B가 성립한다.

    forward(fused, feats, gamma) -> (B, C, h, w)   # 현행 트렁크와 동일 shape
    gamma=None 이면 게이트 없이 모달 **평균**을 더한다(사양이 허용한 대안 합산).
    """

    def __init__(self, dim: int, num_modalities: int, num_layers: int = 1,
                 num_heads: int = 8, mlp_ratio: float = 4.0,
                 ls_init: float = 1.0):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"FUSION.XATTN.LAYERS 는 1 이상이어야 한다 (got {num_layers}).")
        self.m = int(num_modalities)
        self.layers = nn.ModuleList(
            XAttnTrunkLayer(dim, num_modalities, num_heads, mlp_ratio, ls_init)
            for _ in range(int(num_layers)))

    def modal_outputs(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """feats: m x (B,C,h,w) -> 모달별 cross-attended map, 같은 shape."""
        m = len(feats)
        assert m == self.m, f"got {m} modalities, expected {self.m}"
        B, C, h, w = feats[0].shape
        tokens = [f.flatten(2).transpose(1, 2) for f in feats]      # m x (B,N,C)
        for layer in self.layers:
            tokens = layer(tokens)
        return [t.transpose(1, 2).reshape(B, C, h, w) for t in tokens]

    def forward(self, fused: torch.Tensor, feats: List[torch.Tensor],
                gamma: Optional[torch.Tensor] = None) -> torch.Tensor:
        ys = self.modal_outputs(feats)
        if gamma is not None:
            return fused + sum(torch.tanh(gamma[i]) * ys[i] for i in range(len(ys)))
        return fused + sum(ys) / len(ys)


class MeanFusionTrunk(nn.Module):
    """[N2] MLE-SAM(2412.04220) 평균융합 baseline (`MODEL.FUSION.TRUNK: mean`).

    동일백본 통제비교용 경쟁자 재현: 게이트 융합(ReliabilityGatedFusion)의
    출력 fused를 **버리고** per-modal 특징의 산술 평균으로 교체한다 —
    MLE-SAM의 융합이 정확히 이 산술 평균이기 때문이다. 학습 파라미터 0.
    인코더(per-modal LoRA)·FPN+헤드·per-modal 학습손실(aux_ce/VICReg/
    prototype 등 전부 feats 기반)은 그대로 살아 있어, 융합 트렁크 하나가
    두 팔의 유일한 차이가 된다.

    forward(fused, feats, gamma=None) -> (B, C, h, w)   # 기존 트렁크와 동일 계약
    fused/gamma 는 계산에 쓰이지 않는다(_apply_trunk_exp 호출부 시그니처 호환).
    """

    def forward(self, fused: torch.Tensor, feats: List[torch.Tensor],
                gamma: Optional[torch.Tensor] = None) -> torch.Tensor:
        del fused, gamma
        return torch.stack(list(feats), dim=0).mean(dim=0)


class RangeBias(nn.Module):
    """[P56-B] Range-conditioned cross-modal attention bias.

    Adds a per-(query,key) additive pre-softmax logit bias to the cross-modal
    attention so that tokens at similar scene RANGE attract each other:

        bias_ij = −λ_h · |ρ_i − ρ_j| / σ_h ,   ρ = log(r+eps) (LOG_SPACE) or r

    r is the token range map (a scene property, sensor-agnostic) built by the
    model from Depth/LiDAR. λ_h ≥ 0 via softplus, σ_h via exp; per head when
    PER_HEAD else a single shared head. INIT_LAMBDA=0 starts at λ≈0 (byte-near
    identity) but with a LIVE softplus gradient (raw init −18, sigmoid≠0) so λ
    can grow — the pure −inf inverse-softplus would freeze the gradient at 0.

    A token is skipped (bias 0) when its query OR key position is invalid
    (no range measurement there). Key = the concatenation of `key_mult`
    modalities' tokens; ρ is tiled `key_mult` times since range is modal-agnostic.
    Stashes `_last_range_bias_stats` for trainer logging (no trainer change)."""

    _LAMBDA0_RAW = -18.0   # softplus(−18)≈1.5e-8≈0, sigmoid(−18)≈1.5e-8≠0 (live grad)

    def __init__(self, num_heads: int, log_space: bool = True,
                 init_lambda: float = 0.0, init_sigma: float = 1.0,
                 per_head: bool = True, eps: float = 1e-3):
        super().__init__()
        self.log_space = bool(log_space)
        self.per_head = bool(per_head)
        self.eps = float(eps)
        H = int(num_heads) if self.per_head else 1
        if init_lambda > 0:
            raw0 = math.log(math.expm1(float(init_lambda)))
        else:
            raw0 = self._LAMBDA0_RAW
        self.lambda_h = nn.Parameter(torch.full((H,), float(raw0)))
        self.sigma_h = nn.Parameter(torch.full((H,), math.log(float(init_sigma))))
        self._last_range_bias_stats = None

    def rho(self, range_map: torch.Tensor) -> torch.Tensor:
        """(B,1,h,w) range → (B,N) ρ. LOG_SPACE → log(r+eps), else r."""
        r = range_map.flatten(2).squeeze(1).float()               # (B,N)
        return torch.log(r.clamp_min(0.0) + self.eps) if self.log_space else r

    def forward(self, rho: torch.Tensor, valid: torch.Tensor,
                key_mult: int, dtype: torch.dtype) -> torch.Tensor:
        """rho: (B,N) log-range; valid: (B,N) bool; key = ρ tiled `key_mult`×.
        Returns pair_bias (B, H|1, N, N*key_mult) in `dtype`."""
        lam = F.softplus(self.lambda_h)                           # (H,) ≥0
        sig = torch.exp(self.sigma_h)                             # (H,) >0
        coef = -(lam / sig)                                       # (H,)
        rho_k = rho.repeat(1, key_mult)                           # (B,Nk)
        valid_k = valid.repeat(1, key_mult)                       # (B,Nk)
        absd = (rho[:, :, None] - rho_k[:, None, :]).abs()        # (B,N,Nk)
        vmat = (valid[:, :, None] & valid_k[:, None, :]).to(absd.dtype)
        absd = absd * vmat                                        # invalid term → 0
        bias = coef[None, :, None, None] * absd[:, None, :, :]    # (B,H,N,Nk)
        self._last_range_bias_stats = {
            'lambda': lam.detach(), 'sigma': sig.detach(),
            'valid_frac': valid.float().mean().detach()}
        return bias.to(dtype)


class ReliabilityGatedFusion(nn.Module):
    """Cross-modal fusion with RBMA-v2 attention bias + competence output gate.

    forward(feats, gt_mask=None) with feats = list of m (B, C, h, w) maps
    returns (fused (B, C, h, w), aux dict). aux keys (training w/ gt):
      'rbma_cal_loss'  correctness-contrastive calibration loss (P31 port)
      'aux_ce'         mean per-modal auxiliary CE (at 1/4 label res)
      'gate_entropy'   hinge-entropy gate regularizer (0 unless configured)
      'router_reg'     [P36] decisive-router regularizer (only if ROUTER on)
    With ROUTER on, aux also carries 'routed_logits' (B,C,h,w) in train AND
    eval — the model consumes (pops) it as a residual on the head output.
    Always stashed for logging: self._last_rel_auroc / _last_rel_stats /
    self._last_gate_mean (per-modality mean gate weight) / _last_router_mean.
    """

    RBMA_EPS = 1e-8

    def __init__(self,
                 dim: int,
                 num_classes: int,
                 num_modalities: int,
                 num_layers: int = 2,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 aux_hidden: int = 256,
                 # attention bias (RBMA v2): softmax(QK^T/√d + λ1·B_cal + λ2·B_cons)
                 attn_bias: bool = True,
                 lambda1_init: float = 1.0,
                 consistency_bias: bool = True,
                 lambda2_init: float = 0.5,
                 # output competence gate (P33-v2 M3)
                 gate_enable: bool = True,
                 gate_tau: float = 0.25,
                 gate_entropy_reg: float = 0.0,
                 gate_entropy_floor: float = 0.5,
                 veto_floor: bool = True,
                 veto_thresh: float = 0.10,
                 veto_cap: float = 0.05,
                 # calibration (P31/P33 M3)
                 calibrate: bool = True,
                 # [P36] per-class reliability-anchored router (P31 port).
                 # Routed per-class aux logits enter the FINAL prediction as a
                 # residual: final = head_logits + router_alpha · up(routed);
                 # router_alpha zero-init → byte-identical to P35 at start.
                 router_enable: bool = False,
                 router_anchor_lambda: float = 1.0,
                 router_reg_mode: str = 'decisive',
                 router_reg_lambda: float = 0.01,
                 router_alpha_init: float = 0.0,
                 router_hidden: int = 64,
                 # [P37a] CEFR-Head + CA2-NoText anchor. Fusion only HOSTS the
                 # module and exports aux['cefr_ctx']; the model drives the
                 # two-pass flow (pass-1 q → cefr → σ(a) blend → pass 2).
                 # Default OFF → byte-identical P36.
                 cefr_enable: bool = False,
                 cefr_hidden: int = 64,
                 cefr_morph_init: float = -4.0,
                 cefr_anchor_posterior: bool = True,
                 cefr_lambda1: float = 1.0,
                 cefr_lambda2_target: float = 0.5,
                 cefr_lambda2_warmup_ep: int = 10,
                 cefr_reg_lambda: float = 0.01,
                 cefr_entropy_floor: float = 0.5,
                 cefr_hinge_reg: float = 1.0,
                 # [P44-B2] peer 상호증류 (per-modal aux logit 대칭 KL + 관계형 대응).
                 # 손실만 추가 — 모듈/파라미터 0, 추론 경로 불변. Default OFF.
                 p44_mutual_kl: bool = False,
                 p44_mkl_w: float = 0.5,
                 p44_mkl_t: float = 1.0,
                 p44_mkl_warmup_ep: int = 10,
                 p44_rel_corr: bool = False,
                 p44_rc_w: float = 0.1,
                 p44_rc_pairs: int = 2048,
                 p44_rc_mode: str = 'mse',
                 p44_rc_warmup_ep: int = 10,
                 # [P44-V1] presence 재정규화 (결정론적, 추론에도 적용). Default OFF.
                 p44_validity_renorm: bool = False,
                 # [P44-M3/P45] 학습 시 grad-attached aux logit을 model이 재사용
                 p44_export_train_aux: bool = False,
                 # [P54-QAF] 품질 인지 융합 (default OFF → 아래 블록이 QualityHead·
                 # self-attn 층을 생성조차 하지 않아 forward·state_dict 가 QAF 미도입본과
                 # byte-동일. on 이면 융합 직전 feats 에서 감독된 품질 토큰 η̂ 를 계산해
                 # (a) set-attention 의 key 를 막고 (b) 융합 평균을 가중한다).
                 qaf_enable: bool = False,
                 qaf_mask_modals: Optional[List] = None,   # η̂ 를 쓰는 모달(이름/인덱스)
                 qaf_self_attn: bool = True,               # 모달 내 self-attn 1층(공유)
                 qaf_key_mask: bool = True,                # key 로짓 += log(1−η̂+eps)
                 qaf_weighted_mean: bool = True,           # 융합 후 (1−η̂_m) 가중 평균
                 qaf_head_hidden: int = 256,
                 qaf_eps: float = 1e-4,
                 qaf_detach_mask: bool = False,            # true 면 key 마스크에 grad 미전달
                 qaf_modal_names: Optional[List] = None,   # 이름→인덱스 대조용
                 # [P55] 무감독 다중블록 모달 게이트. True 면 qaf_pred 를 외부(model 의
                 # P55Gate)가 forward 인자로 공급하므로 QualityHead 를 만들지 않는다.
                 # (default False → 기존 QAF 경로/파라미터 그대로 = byte-동일.)
                 p55_supplies_pred: bool = False,
                 # [P56-B] 거리 조건화 교차 attention. default OFF → RangeBias 모듈을
                 # 생성조차 하지 않아 forward·state_dict 가 P56-B 미도입본과 byte-동일.
                 range_bias_enable: bool = False,
                 range_bias_log_space: bool = True,
                 range_bias_init_lambda: float = 0.0,
                 range_bias_init_sigma: float = 1.0,
                 range_bias_per_head: bool = True,
                 range_bias_eps: float = 1e-3):
        super().__init__()
        self.num_modalities = num_modalities
        self.num_classes = num_classes
        self.attn_bias = attn_bias
        self.consistency_bias = consistency_bias
        self.gate_enable = gate_enable
        self.gate_tau = gate_tau
        self.gate_entropy_reg = gate_entropy_reg
        self.gate_entropy_floor = gate_entropy_floor
        self.veto_floor = veto_floor
        self.veto_thresh = veto_thresh
        self.veto_cap = veto_cap
        self.calibrate = calibrate

        self.layers = nn.ModuleList(
            CrossModalAttentionLayer(dim, num_heads, mlp_ratio) for _ in range(num_layers))
        self.aux_decoders = nn.ModuleList(
            AuxDecoder(dim, num_classes, aux_hidden) for _ in range(num_modalities))
        if attn_bias:
            self.lambda1 = nn.Parameter(torch.tensor(float(lambda1_init)))
            if consistency_bias:
                self.lambda2 = nn.Parameter(torch.tensor(float(lambda2_init)))
        if calibrate:
            self.rbma_log_temp = nn.Parameter(torch.zeros(num_modalities))
        self.router_enable = router_enable
        self.router_reg_lambda = router_reg_lambda
        if router_enable:
            self.router = PerClassRouter(
                dim, num_classes, num_modalities,
                anchor_lambda=router_anchor_lambda, hidden=router_hidden,
                reg_mode=router_reg_mode)
            self.router_alpha = nn.Parameter(torch.tensor(float(router_alpha_init)))
        self.cefr_enable = cefr_enable
        if cefr_enable:
            self.cefr = CEFRHead(
                dim, num_classes, num_modalities, hidden=cefr_hidden,
                morph_init=cefr_morph_init,
                anchor_posterior=cefr_anchor_posterior,
                lambda1=cefr_lambda1, lambda2_target=cefr_lambda2_target,
                lambda2_warmup_ep=cefr_lambda2_warmup_ep,
                reg_lambda=cefr_reg_lambda, entropy_floor=cefr_entropy_floor,
                hinge_reg=cefr_hinge_reg)

        # [P44-B2/V-1/M-3] 전부 손실·정규화 레벨 (nn.Parameter 0개 추가)
        self.p44_mutual_kl = bool(p44_mutual_kl)
        self.p44_mkl_w = float(p44_mkl_w)
        self.p44_mkl_t = float(p44_mkl_t)
        self.p44_mkl_warmup_ep = int(p44_mkl_warmup_ep)
        self.p44_rel_corr = bool(p44_rel_corr)
        self.p44_rc_w = float(p44_rc_w)
        self.p44_rc_pairs = int(p44_rc_pairs)
        self.p44_rc_mode = str(p44_rc_mode)
        self.p44_rc_warmup_ep = int(p44_rc_warmup_ep)
        self.p44_validity_renorm = bool(p44_validity_renorm)
        self.p44_export_train_aux = bool(p44_export_train_aux)
        self._train_aux_logits = None     # 학습 시 grad-attached aux logits (opt-in)

        # [P54-QAF] 품질 인지 융합. off 면 QualityHead·self-attn 층을 만들지 않는다.
        self.qaf_enable = bool(qaf_enable)
        self.qaf_key_mask = bool(qaf_key_mask)
        self.qaf_weighted_mean = bool(qaf_weighted_mean)
        self.qaf_self_attn_on = bool(qaf_self_attn)
        self.qaf_eps = float(qaf_eps)
        self.qaf_detach_mask = bool(qaf_detach_mask)
        self.p55_supplies_pred = bool(p55_supplies_pred)
        # [G-signal 치환 검정] η̂ 오버라이드 훅. None(기본)이면 forward 무변경.
        # callable(qaf_pred: dict) -> qaf_pred: dict 을 넣으면 quality_head 예측을
        # 교체한다(tools/qaf_permutation_test.py 가 셔플/0 함수를 주입). off 경로 불변.
        self._qaf_eta_override = None
        self.qaf_mask_idx: List[int] = []
        self.quality_head = None
        self.qaf_self_layer = None
        if self.qaf_enable:
            names = list(qaf_modal_names) if qaf_modal_names else []
            want = list(qaf_mask_modals) if qaf_mask_modals is not None else []
            idx = []
            for wnm in want:
                if isinstance(wnm, int):
                    if 0 <= wnm < num_modalities:
                        idx.append(int(wnm))
                elif wnm in names:
                    idx.append(names.index(wnm))
                else:
                    # 조용한 no-op 금지: MASK_MODALS 원소가 실제 모달과 대조되지 않으면
                    # 품질 마스크가 아무 key 에도 안 걸린다 → 시끄럽게 막는다.
                    raise ValueError(
                        f"[QAF] MASK_MODALS 원소 {wnm!r} 가 DATASET.MODALS({names})에 "
                        f"없다 (이름 대조 실패, 하드코딩 금지).")
            self.qaf_mask_idx = sorted(set(idx))
            if not self.p55_supplies_pred:
                # [P55] p55_supplies_pred 면 QualityHead 를 만들지 않는다 — η̂ 는 model
                # 의 P55Gate 가 forward 인자로 공급한다(감독 품질 헤드 없음).
                self.quality_head = QualityHead(dim, num_modalities, hidden=qaf_head_hidden)
            if self.qaf_self_attn_on:
                # CrossModalAttentionLayer 재사용(kv=자기 토큰) — 가중치 1벌 공유.
                self.qaf_self_layer = CrossModalAttentionLayer(dim, num_heads, mlp_ratio)

        # [P56-B] 거리 조건화 교차 attention. off → 모듈 미생성 = byte-동일.
        self.range_bias_enable = bool(range_bias_enable)
        self.range_bias = None
        if self.range_bias_enable:
            self.range_bias = RangeBias(
                num_heads=num_heads, log_space=range_bias_log_space,
                init_lambda=range_bias_init_lambda,
                init_sigma=range_bias_init_sigma,
                per_head=range_bias_per_head, eps=range_bias_eps)

        self._last_rel_auroc = None
        self._last_rel_stats = None
        self._last_gate_mean = None
        self._last_router_mean = None
        # [analysis] eval 전용 스태시 (tools/seg_analysis 계열이 소비; 학습 영향 0)
        self._last_aux_logits = None      # m x (B,C,h,w) per-modal aux decoder logits
        self._last_rel_spatial = None     # (m,B,1,h,w) calibrated reliability
        self._last_gate_spatial = None    # (m,B,1,h,w) competence gate weights

    # ── signals ──────────────────────────────────────────────────────────────
    def _temps(self, grad_ok: bool) -> Optional[torch.Tensor]:
        if not self.calibrate:
            return None
        T = self.rbma_log_temp.exp().clamp(min=0.05, max=20.0)
        return T if grad_ok else T.detach()

    def _compute_signals(self, aux_logits: List[torch.Tensor]):
        """From per-modal aux logits (B, C, h, w) compute, all at token res:
          rel_cal   (m,B,1,h,w)  calibrated self-entropy reliability (gate + B_cal)
          corr_veto (m,B,1,h,w)  P32 veto-blended corroboration      (veto floor)
          b_cons    (m,B,1,h,w)  centered leave-one-out Bhattacharyya (B_cons)
        Math is the P32._compute_bias_source / P33._stash_comp_rel port; grads
        flow only through T (and only when gate_entropy_reg > 0, P33 convention).
        """
        m = len(aux_logits)
        grad_T = bool(self.training and self.gate_entropy_reg > 0)
        T = self._temps(grad_ok=grad_T)
        C = aux_logits[0].shape[1]
        logC = math.log(C)

        probs, rel_cal, selfent = [], [], []
        for i in range(m):
            lg = aux_logits[i].float().detach()          # training-free signal
            lg_cal = lg / T[i] if T is not None else lg
            p_cal = F.softmax(lg_cal, dim=1)
            ent = -(p_cal * torch.log(p_cal + self.RBMA_EPS)).sum(dim=1, keepdim=True)
            rel_cal.append(1.0 - ent / logC)             # calibrated self-entropy
            with torch.no_grad():
                # corroboration path is temperature-free — matches the validated
                # P32 diagnostic exactly (tools/eval_reliability_auroc.py).
                p = F.softmax(lg, dim=1)
                p = p / p.sum(dim=1, keepdim=True).clamp(min=EPS)
                e = -(p * torch.log(p + self.RBMA_EPS)).sum(dim=1, keepdim=True)
                probs.append(p)
                selfent.append(1.0 - e / logC)
        rel_cal = torch.stack(rel_cal, dim=0)            # (m,B,1,h,w)

        with torch.no_grad():
            p_sum = torch.stack(probs, dim=0).sum(dim=0)
            corr_list, veto_list = [], []
            for i in range(m):
                cons = ((p_sum - probs[i]) / max(m - 1, 1)).clamp_min(0)
                corr = (probs[i] * cons).clamp_min(0).sqrt().sum(dim=1, keepdim=True)
                others = [selfent[j] for j in range(m) if j != i]
                others_max = (torch.stack(others, dim=0).amax(dim=0)
                              if others else torch.zeros_like(selfent[i]))
                g = (selfent[i] - others_max).clamp(0, 1)      # unique-confidence veto gate
                veto_list.append((g * selfent[i] + (1.0 - g) * corr).clamp(0, 1))
                corr_list.append(corr)
            corr_veto = torch.stack(veto_list, dim=0)          # (m,B,1,h,w)
            corr_stack = torch.stack(corr_list, dim=0)
            b_cons = corr_stack - corr_stack.mean(dim=0, keepdim=True)
        return rel_cal, corr_veto, b_cons

    # ── gate (P33-v2 M3: soft + hinge-entropy + training-free veto floor) ────
    def _gate(self, rel_cal: torch.Tensor, corr_veto: torch.Tensor,
              presence: Optional[torch.Tensor] = None):
        m = rel_cal.shape[0]
        w = F.softmax(rel_cal / self.gate_tau, dim=0)          # (m,B,1,h,w)
        if presence is not None:
            # [P44-V1] 데이터 부재 픽셀의 가중을 정확히 0으로 만들고 present
            # 모달 위에서 재정규화 (veto floor보다 먼저 — veto는 학습-무관
            # '값' 판정이고 이건 '존재' 판정이라 상위 사실이다).
            w = P44.renormalize_over_present(w, presence)
        if self.veto_floor and m > 1:
            with torch.no_grad():
                low = (corr_veto < self.veto_thresh).float()   # extreme-low corr_veto
                cap = low * self.veto_cap + (1.0 - low)        # cap only flagged modals
            w = torch.minimum(w, cap)
            w = w / w.sum(dim=0, keepdim=True).clamp(min=EPS)
        gate_ent = None
        if self.training and self.gate_entropy_reg > 0:
            # hinge: penalize only when mixing entropy drops BELOW the floor
            # (AECF collapse warning — do not push toward uniform, only prevent
            # single-modality collapse). Grads reach T via rel_cal.
            H = -(w * (w + 1e-8).log()).sum(dim=0).mean()
            gate_ent = self.gate_entropy_reg * F.relu(self.gate_entropy_floor - H)
        self._last_gate_mean = w.detach().mean(dim=(1, 2, 3, 4))
        if not self.training:
            self._last_gate_spatial = w.detach()
        return w, gate_ent

    # ── calibration loss: exact P31._calibration_loss port ──────────────────
    def _calibration_loss(self, aux_logits_list, gt_mask):
        gt = gt_mask.long()
        Ht, Wt = max(1, gt.shape[-2] // 4), max(1, gt.shape[-1] // 4)
        gt_ds = F.interpolate(gt.unsqueeze(1).float(), size=(Ht, Wt),
                              mode='nearest').squeeze(1).long()
        valid = gt_ds != 255
        T = self.rbma_log_temp.exp().clamp(min=0.05, max=20.0)
        total = None
        aurocs, rel_mu, rel_sd = [], [], []
        for i, logits in enumerate(aux_logits_list):
            C = logits.shape[1]
            lg = F.interpolate(logits.float(), size=(Ht, Wt),
                               mode='bilinear', align_corners=False) / T[i]
            p = F.softmax(lg, dim=1)
            ent = -(p * (p + 1e-8).log()).sum(dim=1) / math.log(C)
            pred = lg.argmax(dim=1)
            wrong = (pred != gt_ds) & valid
            correct = (pred == gt_ds) & valid
            l_wrong = ((1.0 - ent) * wrong.float()).sum() / wrong.float().sum().clamp(min=1.0)
            l_correct = (ent * correct.float()).sum() / correct.float().sum().clamp(min=1.0)
            li = l_wrong + l_correct
            total = li if total is None else total + li
            with torch.no_grad():
                score = (1.0 - ent).detach()[valid].float()
                lab = correct[valid]
                n1 = lab.sum().float(); n0 = lab.numel() - lab.sum().float()
                if n1 > 0 and n0 > 0:
                    order = score.argsort()
                    ranks = torch.zeros_like(score)
                    ranks[order] = torch.arange(1, score.numel() + 1,
                                                device=score.device, dtype=score.dtype)
                    auroc = ((ranks[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()
                else:
                    auroc = float('nan')
                aurocs.append(auroc)
                rel_mu.append(score.mean().item())
                rel_sd.append(score.std().item())
        self._last_rel_auroc = aurocs
        self._last_rel_stats = (rel_mu, rel_sd)
        return total / len(aux_logits_list)

    # ── [P54-QAF] set-attention + key 마스크 ─────────────────────────────────
    def _qaf_cross_attend(self, tokens: List[torch.Tensor], qaf_pred: dict,
                          bias_flat: Optional[List[torch.Tensor]],
                          B: int, C: int, h: int, w: int,
                          pair_bias: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """QAF 융합 경로. off 경로(_qaf_enable=False)에서는 절대 호출되지 않는다.

        1) 모달 내 self-attention 1층(공유) — cross 앞.
        2) 모달 간 set-attention: 모달 i query, key/value = **모든 모달 토큰**(자기
           포함). MASK_MODALS 의 key 토큰 (m,t) 로짓에 log(1 − η̂_{m,t} + eps) 를
           pre-softmax 로 더한다(η̂=0 → 0 = 항등). 다른 모달 key 는 0. attn_bias 가
           켜져 있으면 RBMA 바이어스도 같은 key 에 더한다(별도 축, 무손실 결합).
        """
        m = len(tokens)
        if self.qaf_self_layer is not None:
            tokens = [self.qaf_self_layer(tokens[i], tokens[i], None)
                      for i in range(m)]
        eta_tok = qaf_pred['eta_token']                      # (B,m,h,w) fp32
        mask_bias: List[Optional[torch.Tensor]] = [None] * m
        if self.qaf_key_mask:
            for j in self.qaf_mask_idx:
                et = eta_tok[:, j].reshape(B, -1)            # (B,N)
                # log(1 − η̂) 의 eps-floor 판: η̂=0 → log(1)=0 (정확한 항등),
                # η̂→1 → log(eps) (−∞ 대신 유한). 제안서 §2-2 "η̂=0 → 0 = 항등".
                eb = torch.log((1.0 - et).clamp_min(self.qaf_eps))
                mask_bias[j] = eb.detach() if self.qaf_detach_mask else eb
        need_bias = (bias_flat is not None) or any(mb is not None for mb in mask_bias)
        key_bias = None
        if need_bias:
            parts = []
            for j in range(m):
                b = tokens[j].new_zeros(B, tokens[j].shape[1])
                if bias_flat is not None:
                    b = b + bias_flat[j]
                if mask_bias[j] is not None:
                    b = b + mask_bias[j].to(b.dtype)
                parts.append(b)
            key_bias = torch.cat(parts, dim=1)               # (B, N_total)
        kv = torch.cat(tokens, dim=1)                        # 전 모달(자기 포함)
        fused_tokens = []
        for i in range(m):
            x = tokens[i]
            for layer in self.layers:
                x = (layer(x, kv, key_bias) if pair_bias is None
                     else layer(x, kv, key_bias, pair_bias))   # [P56-B] None 이면 기존 호출 그대로
            fused_tokens.append(x.transpose(1, 2).reshape(B, C, h, w))
        return fused_tokens

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(self, feats: List[torch.Tensor],
                gt_mask: Optional[torch.Tensor] = None,
                img_mask: Optional[torch.Tensor] = None,   # [P42-M1/발견C] (B,) 또는 [P44-B3] (B,1,H,W)
                img_idx: int = -1,                         # img 모달 인덱스
                presence: Optional[torch.Tensor] = None,   # [P44-V1] (m,B,1,h,w)
                epoch: int = 0,                            # [P44-B2] warmup 게이팅용
                qaf_labels: Optional[dict] = None,         # [P54-QAF] Degrader 라벨(열화 패스)
                qaf_pred_in: Optional[dict] = None,        # [P55] model 의 게이트가 공급한 η̂
                range_map: Optional[torch.Tensor] = None,  # [P56-B] (B,1,h,w) 토큰 거리값
                range_valid: Optional[torch.Tensor] = None # [P56-B] (B,1,h,w) bool 유효 마스크
                ) -> Tuple[torch.Tensor, dict]:
        m = len(feats)
        assert m == self.num_modalities, f"got {m} modalities, expected {self.num_modalities}"
        B, C, h, w = feats[0].shape
        aux: dict = {}

        # 1) per-modal aux decode (grad-attached: trains decoders + T)
        aux_logits = [self.aux_decoders[i](feats[i]) for i in range(m)]
        # [P44-M3/P45] model이 같은 텐서를 재사용하도록 opt-in 스태시 (재계산 방지).
        self._train_aux_logits = (aux_logits if (self.training
                                                 and self.p44_export_train_aux)
                                  else None)

        # [2026-10-22] 센서 하나에는 교차 증거가 없으므로 융합·veto 없이 항등 반환.
        if m == 1:
            fused = feats[0]
            if not self.training:
                self._last_aux_logits = [al.detach() for al in aux_logits]
                self._last_rel_spatial = feats[0].new_ones((1, B, 1, h, w))
                self._last_gate_spatial = self._last_rel_spatial
            self._last_gate_mean = feats[0].new_ones((1,))
            if self.training and gt_mask is not None:
                aux['aux_ce'] = feats[0].new_zeros(())
            return fused, aux

        # 2) reliability signals
        rel_cal, corr_veto, b_cons = self._compute_signals(aux_logits)
        b_cal = rel_cal.detach() - rel_cal.detach().mean(dim=0, keepdim=True)
        if not self.training:
            self._last_aux_logits = [al.detach() for al in aux_logits]
            self._last_rel_spatial = rel_cal.detach()

        # 3) cross-modal attention with per-key additive bias.
        #    Key set for modality i = concat of the other modalities' tokens;
        #    a key token at location s of modality j carries bias
        #    λ1·B_cal_j(s) + λ2·B_cons_j(s)  — added pre-softmax (RBMA form).
        tokens = [f.flatten(2).transpose(1, 2) for f in feats]      # m x (B, N, C)
        if self.attn_bias:
            bias_maps = self.lambda1 * b_cal                        # grads reach λ1
            if self.consistency_bias:
                bias_maps = bias_maps + self.lambda2 * b_cons       # secondary term
            bias_flat = [bias_maps[j].flatten(1) for j in range(m)]  # m x (B, N)
        # [P56-B] 거리 편향 텐서 — 장면 거리 ρ 는 모달 무관이라 쿼리 모달·두 층에
        # 걸쳐 동일하다(한 번만 계산해 재사용). off(range_bias None) 또는 range_map
        # 미공급이면 None → 아래 두 경로가 기존과 byte-동일하게 흐른다.
        pair_bias = None
        if self.range_bias is not None and range_map is not None:
            rho = self.range_bias.rho(range_map)                     # (B,N)
            if range_valid is not None:
                valid_tok = range_valid.flatten(2).squeeze(1).bool()  # (B,N)
            else:
                valid_tok = torch.ones_like(rho, dtype=torch.bool)
            key_mult = m if self.qaf_enable else (m - 1)
            pair_bias = self.range_bias(rho, valid_tok, key_mult, tokens[0].dtype)
        # [P54-QAF] 품질 토큰(융합 직전 feats 에서, fp32). off 면 None → 아래 분기가
        # 기존 "나머지 모달 concat" 경로를 그대로 탄다(코드 경로 분기, 무수정 원칙).
        # [P55] qaf_pred_in 이 오면 그것을(외부 게이트), 아니면 QualityHead 예측을 쓴다.
        # QualityHead 가 없고(P55) qaf_pred_in 도 없으면 None → 아래 분기가 감당한다.
        if self.qaf_enable:
            if qaf_pred_in is not None:
                qaf_pred = qaf_pred_in
            elif self.quality_head is not None:
                qaf_pred = self.quality_head(feats)
            else:
                qaf_pred = None
        else:
            qaf_pred = None
        if qaf_pred is not None and self._qaf_eta_override is not None:
            # [G-signal 치환 검정] η̂ 를 외부(도구)에서 교체. override None(정상)이면
            # 이 분기를 타지 않아 기존 QAF 경로와 byte-동일.
            qaf_pred = self._qaf_eta_override(qaf_pred)
        if self.qaf_enable:
            fused_tokens = self._qaf_cross_attend(
                tokens, qaf_pred, (bias_flat if self.attn_bias else None), B, C, h, w,
                pair_bias=pair_bias)
        else:
            fused_tokens = []
            for i in range(m):
                kv = torch.cat([tokens[j] for j in range(m) if j != i], dim=1)
                key_bias = None
                if self.attn_bias:
                    key_bias = torch.cat([bias_flat[j] for j in range(m) if j != i], dim=1)
                x = tokens[i]
                for layer in self.layers:
                    x = (layer(x, kv, key_bias) if pair_bias is None
                         else layer(x, kv, key_bias, pair_bias))   # [P56-B] None 이면 기존 호출 그대로
                fused_tokens.append(x.transpose(1, 2).reshape(B, C, h, w))

        # 4) output fusion: competence gate (calibrated self-entropy, veto floor)
        if self.qaf_enable and self.qaf_weighted_mean and m >= 2:
            # [P54-QAF] (1 − η̂_m) 정규화 가중 평균. MASK_MODALS 만 가중, 나머지 1.
            # 가중은 η̂ 의 고정 함수(학습 파라미터 아님) — H1(학습 게이트 상수수렴) 재발 차단.
            eta_s = qaf_pred['eta_scalar']                       # (B,m) fp32
            cols = [(1.0 - eta_s[:, i]) if i in self.qaf_mask_idx
                    else eta_s.new_ones(B) for i in range(m)]
            wts = torch.stack(cols, dim=1)                       # (B,m)
            wts = wts / wts.sum(dim=1, keepdim=True).clamp_min(self.qaf_eps)
            fused = sum(wts[:, i].to(fused_tokens[i].dtype).view(B, 1, 1, 1)
                        * fused_tokens[i] for i in range(m))
            self._last_gate_mean = wts.detach().float().mean(dim=0)   # (m,) 로깅 호환
        elif self.gate_enable and m >= 2:
            wgt, gate_ent = self._gate(rel_cal, corr_veto, presence)
            fused = sum(wgt[i] * fused_tokens[i] for i in range(m))
            if gate_ent is not None:
                aux['gate_entropy'] = gate_ent
        else:
            fused = sum(fused_tokens) / m
            self._last_gate_mean = None

        # 4b) [P36] per-class reliability-anchored router (train AND eval — the
        #     routed residual is part of the prediction). Anchor = detached
        #     rel_cal (training-free signal, P31 convention); heads see the
        #     PRE-fusion feats; routed logits reweight the per-modal aux logits.
        #     The model adds them to the head output scaled by router_alpha.
        if self.router_enable and m >= 2:
            w_route, route_reward = self.router(feats, rel_cal.detach(), presence)
            aux['routed_logits'] = sum(
                w_route[i] * aux_logits[i].float() for i in range(m))
            self._last_router_mean = self.router._last_w_mean
            if self.training and self.router_reg_lambda > 0:
                # 'decisive' returns a REWARD → negate into an added loss
                aux['router_reg'] = self.router_reg_lambda * (-route_reward)

        # 4c) [P37a] CEFR context export — the model (which owns FPN+head) runs
        #     pass 1 on `fused` to get q = softmax(logits1).detach() at stride
        #     16, then calls self.cefr and blends via σ(a). All anchor signals
        #     are DETACHED here (training-free, P31 convention); the calibrated
        #     per-modal posterior reuses the aux decoders + temperatures T_i.
        if self.cefr_enable and m >= 2:
            # ⚠️ [P44-V1] presence 재정규화는 gate/router에만 적용된다. CEFR은
            # P44 config에서 전부 off(반증 계열)이므로 범위 밖 — CEFR을 되살릴
            # 일이 생기면 cefr.forward의 softmax에도 같은 재정규화가 필요하다.
            log_post = None
            if self.cefr.anchor_posterior:
                with torch.no_grad():
                    T = self._temps(grad_ok=False)
                    log_post = torch.stack([
                        F.log_softmax(
                            aux_logits[i].float().detach()
                            / (T[i] if T is not None else 1.0), dim=1)
                        for i in range(m)], dim=0).clamp_(min=-14.0)
            aux['cefr_ctx'] = {'fused_tokens': fused_tokens,
                               'rel_cal': rel_cal.detach(),
                               'log_post': log_post}

        # 5) training losses
        if self.training and gt_mask is not None:
            Ht, Wt = max(1, gt_mask.shape[-2] // 4), max(1, gt_mask.shape[-1] // 4)
            gt_ds = F.interpolate(gt_mask.unsqueeze(1).float(), size=(Ht, Wt),
                                  mode='nearest').squeeze(1).long()
            ce = []
            for i, al in enumerate(aux_logits):
                lg = F.interpolate(al.float(), size=(Ht, Wt), mode='bilinear',
                                   align_corners=False)
                if img_mask is not None and i == img_idx and img_mask.dim() == 1:
                    # [발견C] masked img 샘플 제외 — 0-입력에서 GT를 예측하도록 img 브랜치를
                    # 학습시키는 오염(위치기반 장면 prior 환각) 방지. 비마스킹 샘플만 CE.
                    keep = (img_mask < 0.5).nonzero(as_tuple=True)[0]
                    ce.append(ce_ignore255(lg[keep], gt_ds[keep])
                              if keep.numel() > 0 else lg.new_zeros(()))
                elif img_mask is not None and i == img_idx:
                    # [P44-B3] 국소 마스킹판 발견C — **지워진 영역의 픽셀만** ignore.
                    # 같은 샘플의 살아 있는 영역은 정상 학습된다(전역 제외보다 신호 보존).
                    reg = F.interpolate(img_mask.float(), size=(Ht, Wt),
                                        mode='nearest')[:, 0] > 0.5
                    gt_i = torch.where(reg, torch.full_like(gt_ds, 255), gt_ds)
                    ce.append(F.cross_entropy(lg, gt_i, ignore_index=255)
                              if bool((gt_i != 255).any()) else lg.new_zeros(()))
                else:
                    ce.append(ce_ignore255(lg, gt_ds))
            aux['aux_ce'] = sum(ce) / len(ce)
            if self.calibrate:
                aux['rbma_cal_loss'] = self._calibration_loss(aux_logits, gt_mask)
            # [P44-B2] peer 상호증류: 강한 브랜치(img)의 사후분포를 약한 브랜치가
            # 따라가고 **그 역도 성립**(teacher 없음, stop-grad 없음) → 약한 모달로
            # gradient가 들어간다. GT부터 맞춘 뒤 켜도록 WARMUP_EP 전에는 정확히 0.
            if self.p44_mutual_kl and m >= 2 and epoch >= self.p44_mkl_warmup_ep:
                pw = None
                if img_mask is not None and img_idx >= 0 and img_mask.dim() > 1:
                    # 지워진 영역의 img 예측은 쓰레기 — 그 픽셀은 쌍에서 제외
                    reg16 = F.interpolate(img_mask.float(), size=(h, w),
                                          mode='nearest')
                    pw = [None] * m
                    pw[img_idx] = (reg16 < 0.5).float()
                elif img_mask is not None and img_idx >= 0:
                    pw = [None] * m
                    pw[img_idx] = (img_mask < 0.5).float().view(-1, 1, 1, 1)
                aux['p44_mutual_kl'] = self.p44_mkl_w * P44.mutual_kl(
                    aux_logits, temperature=self.p44_mkl_t, pixel_weights=pw)
            if self.p44_rel_corr and m >= 2 and epoch >= self.p44_rc_warmup_ep:
                aux['p44_rel_corr'] = self.p44_rc_w * P44.relational_correspondence(
                    feats, num_pairs=self.p44_rc_pairs, mode=self.p44_rc_mode)
        # [P54-QAF] 품질/항등 손실(raw — 가중은 트레이너). 라벨(열화 패스)이 있으면
        # quality_loss, 없으면(clean 패스) L_id = mean(η̂). 두 손실은 서로 다른
        # 패스에서만 나오므로 같은 배치에서 항등과 품질이 충돌하지 않는다.
        if (self.qaf_enable and self.training and qaf_pred is not None
                and self.quality_head is not None):
            # [P55] quality_head 가 없으면(외부 게이트 공급) 감독 품질/항등 손실을 만들지
            # 않는다 — P55 는 세그 손실만 게이트로 흘려보낸다(제안서 target: none).
            if qaf_labels is not None:
                aux['qaf_quality_loss'] = quality_loss(qaf_pred, qaf_labels)['total']
            else:
                aux['qaf_identity_loss'] = 0.5 * (
                    qaf_pred['eta_scalar'].float().mean()
                    + qaf_pred['eta_token'].float().mean())
        return fused, aux
