"""[SGA] 구조 안내 어댑터 — ReliaDINO 백본 특징 지도에 붙는 병목 변형 합성곱.

진단·설계: decisions 후보 "나"(구조 안내 어댑터). 각 센서는 동결 ViT 를 따로 통과하고
센서별 LoRA 만 다르다. 이 모듈은 탭 블록(MODEL.TAPS.LAYERS 4개)에서 각 센서의 특징 지도
X 에 작은 병목 변형 합성곱을 잔차로 더한다. 핵심은 "어디를 볼지(오프셋·변조)"를 자기
특징이 아니라 고해상 stem 의 구조 특징에서 예측하고, 모든 센서가 같은 안내를 쓴다는 것이다.
기본 P[k] 는 센서 공유이며 offset_head='per_sensor' 는 센서 전용 P[s][k] 를 쓴다.
guide_weights=True 는 detach 한 센서 선택 무게 Wg 를 구조 특징 S 에 이어 붙인다.
guide_contrast=True 는 c2·c3 센서별 국소 대비 Cg 를 파라미터·gradient 없이 계산해
G=[S, Wg(선택), Cg] 순서로 이어 붙인다.
각 센서는 그 자리에서 자기 특징만 모아 자기 특징 지도에 더한다. stem 에서 백본 쪽으로는
좌표와 변조 값만 넘어간다. 추론 때 결측 센서를 알려 주는 입력은 넣지 않는다.

off(기본, MODEL.SGA.ENABLE=false): build_reliadino 가 이 모듈을 아예 만들지 않으므로
forward·state_dict 가 기존과 byte-동일하다(off 계약).

초기화(켠 직후 off 등가 보장):
  · U(센서 전용 up 투영) weight·bias = 0 → 잔차 0 → 출력이 off 와 같다.
  · P(오프셋·변조 예측 conv) weight·bias = 0 → 초기 offset=0, mask=1 → deform_conv2d 가
    커널 W 의 보통 3×3 conv 와 같다.
  · alpha(지점별 학습 스칼라) 초기값 1.0. W·D·접기 conv 는 기본 초기화.
모드에 따라 쓰지 않는 파라미터는 만들지 않는다(DDP unused-parameter 방지).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

from .detail_branch import _norm2d
from .encoder import LayerNorm2d


class _StructureFold(nn.Module):
    """고해상 stem 의 레벨 투영 특징(c1 s4, c2 s8, c3 s16; dim=HIRES_ADAPTER.DIM)을
    stride-16 격자의 구조 특징 S(B, STRUCT_DIM, h, w)로 접는다. c4 는 쓰지 않는다.

    레벨마다 1×1 conv 로 채널을 줄인 뒤(c1→16, c2→32, c3→64) pixel_unshuffle(c1 은 4,
    c2 는 2, c3 은 1)로 stride-16 격자에 맞추고, 각각 1×1 conv 로 STRUCT_DIM 으로 올려
    더한 뒤 정규화한다. `use_sel` 이면 레벨마다 센서 공유 1×1 conv(dim→1, 0 초기화)로
    점수를 내어 센서 축 softmax 가중합 `mix = n·Σ_m w_m·pj_m` 을 만든다(0 초기화라 처음엔
    단순 합과 같다). side_private 는 섞지 않고 센서 자신의 pj 만 접는다(use_sel=False)."""

    _REDUCE = (16, 32, 64)     # 레벨별 축소 채널(c1, c2, c3)
    _FACTOR = (4, 2, 1)        # pixel_unshuffle 계수(c1 은 s4→s16, c2 는 s8→s16, c3 은 동일)

    def __init__(self, hires_dim: int, struct_dim: int, n_sensors: int,
                 use_sel: bool, norm: str = 'gn'):
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.reduce = nn.ModuleList(
            nn.Conv2d(hires_dim, self._REDUCE[k], 1) for k in range(3))
        self.up = nn.ModuleList(
            nn.Conv2d(self._REDUCE[k] * self._FACTOR[k] * self._FACTOR[k], struct_dim, 1)
            for k in range(3))
        self.struct_norm = _norm2d(norm, struct_dim)
        if use_sel:
            # 센서 공유 레벨별 선택 conv. weight 0 초기화 → 초기 가중치 균등(단순 합).
            # bias 는 두지 않는다: 센서 공유 conv 의 bias 는 모든 센서의 점수에 같은 값을
            # 더해 센서 축 softmax 에서 상쇄되므로 gradient 가 항상 0 인 죽은 파라미터다.
            self.sel = nn.ModuleList(nn.Conv2d(hires_dim, 1, 1, bias=False) for _ in range(3))
            for conv in self.sel:
                nn.init.constant_(conv.weight.data, 0.0)
        else:
            self.sel = None

    def mix_levels(self, per_level_pj: List[List[torch.Tensor]], keep_weights: bool = False
                   ) -> (List[torch.Tensor], Optional[List[torch.Tensor]]):
        """센서별 레벨 투영(레벨 3개 × 센서 n개)을 센서 축으로 섞는다.

        반환: (mixed[3], sel_weights|None). sel_weights 는 평가 또는 keep_weights 때만,
        레벨별 (B, n, Hk, Wk) 센서 가중치. use_sel=False(side_private)에서는 호출하지
        않는다(모델이 센서 하나의 pj 만 넘긴다)."""
        n = self.n_sensors
        mixed, sel_weights = [], []
        for k in range(3):
            pjs = per_level_pj[k]                                   # n × (B, dim, Hk, Wk)
            scores = torch.stack([self.sel[k](p) for p in pjs], 0)  # (n, B, 1, Hk, Wk)
            w = F.softmax(scores, dim=0)                            # 센서 축 softmax
            mix = pjs[0].new_zeros(pjs[0].shape)
            for j in range(n):
                mix = mix + w[j] * pjs[j]
            mixed.append(float(n) * mix)
            if (not self.training) or keep_weights:
                sel_weights.append(w.squeeze(2).permute(1, 0, 2, 3).detach())  # (B,n,Hk,Wk)
        return mixed, (sel_weights if ((not self.training) or keep_weights) else None)

    def forward(self, levels3: List[torch.Tensor], target_hw) -> torch.Tensor:
        """levels3: 접을 레벨 3개(c1,c2,c3), 각 (B, dim, Hk, Wk). target_hw: 토큰 격자 (h,w)."""
        th, tw = int(target_hw[0]), int(target_hw[1])
        acc, ref_hw = None, None
        for k in range(3):
            t = self.reduce[k](levels3[k])
            r = self._FACTOR[k]
            if r > 1:
                H, W = int(t.shape[-2]), int(t.shape[-1])
                Hc, Wc = (H // r) * r, (W // r) * r
                # 입력이 16 의 배수가 아니면 pixel_unshuffle 계수로 나눠떨어지도록
                # 오른쪽·아래를 crop 한다. 버려지는 경계 몇 px 는 구조 안내(좌표·변조)
                # 에만 쓰여 분할 정합에 미치는 영향이 작다.
                if (Hc, Wc) != (H, W):
                    t = t[..., :Hc, :Wc]
                t = F.pixel_unshuffle(t, r)
            t = self.up[k](t)
            if ref_hw is None:
                ref_hw = t.shape[-2:]
            elif t.shape[-2:] != ref_hw:
                t = F.interpolate(t, size=ref_hw, mode='bilinear', align_corners=False)
            acc = t if acc is None else acc + t
        acc = self.struct_norm(acc)
        if acc.shape[-2:] != (th, tw):   # patch14 등 토큰 격자와 크기가 다르면 맞춘다
            acc = F.interpolate(acc, size=(th, tw), mode='bilinear', align_corners=False)
        return acc


class StructureGuidedAdapter(nn.Module):
    """탭 블록 4개에서 센서 특징 지도에 병목 변형 합성곱 잔차를 더하는 어댑터.

    `apply(X, modality_idx, k, guidance)` — X(B,C,h,w) 패치 토큰 맵, k 는 적용 지점(0~3),
    modality_idx 는 센서 인덱스, guidance 는 모델이 센서 루프 전에 심은 stem 안내다.

    GUIDE(오프셋의 출처 G):
      · side         : 고해상 stem 센서별 투영을 위치별로 섞은 구조 특징 S(모든 센서 공유).
      · side_private : 센서 자신의 stem 투영만으로 만든 S_s(섞지 않음).
      · self         : 자기 병목 특징 B_s(stem 미사용).
    PASS:
      · offsets : B_s=D[s][k](LN(X)) → om=P[k](G) → deform_conv2d(B_s, offset, W[k], mask).
        기본 P[k] 는 센서 공유, offset_head='per_sensor' 의 P[s][k] 는 센서 전용.
        guide_weights=True 면 G=[S, Wg] 이며 Wg 는 detach 한 센서 선택 무게다.
        guide_contrast=True 면 c2·c3 국소 대비 Cg 를 파라미터·gradient 없이 계산해
        G=[S, Wg(있을 때), Cg] 순서로 쓴다.
      · values  : Y=conv3x3[k](Gv[k](S))(곁가지 값 주입, 대조군; GUIDE=side 만 허용).
    두 경우 모두 X ← X + alpha[k]·U[s][k](GELU(LN2d(Y))), U·P 0 초기화.
    exchange='guided' 는 다른 센서의 어댑터 적용 전 백본 탭 특징을 detach 한 사전 패스
    guidance['src'] 에서 읽어 병목 값을 섞는다. res_gate='sensor_softmax' 는 잔차 세기를
    센서 축 softmax 로 묶는다. 센서별 머리 채널은 [0:18] 오프셋, [18:27] 변조,
    [27:27+A-1] 출처, 그 다음 1채널 빌림, 마지막 선택 1채널 게이트 순서다."""

    def __init__(self, num_modalities: int, embed_dim: int, bottleneck_dim: int,
                 struct_dim: int, guide: str, pass_mode: str,
                 hires_dim: int = 0, modal_indices: Optional[Sequence[int]] = None,
                 apply_indices: Optional[Sequence[int]] = None,
                 norm: str = 'gn', offset_head: str = 'shared',
                 guide_weights: bool = False, guide_contrast: bool = False,
                 exchange: str = 'none', res_gate: str = 'none',
                 rel_head: str = 'none', rel_detach: bool = True,
                 rel_self_bias: float = 4.0, rel_sharp: float = 1.0,
                 rel_input: str = 'none'):
        super().__init__()
        self.num_modalities = int(num_modalities)
        self.embed_dim = int(embed_dim)          # C
        self.dim = int(bottleneck_dim)           # d_b (병목 차원)
        self.struct_dim = int(struct_dim)
        self.guide = str(guide).lower()
        self.pass_mode = str(pass_mode).lower()
        self.offset_head = str(offset_head).lower()
        self.guide_weights = bool(guide_weights)
        self.guide_contrast = bool(guide_contrast)
        self.exchange = str(exchange).lower()
        self.res_gate = str(res_gate).lower()
        self.rel_head = str(rel_head).lower()
        self.rel_input = str(rel_input).lower()
        self.rel_detach = bool(rel_detach)
        if self.exchange not in ('none', 'guided', 'reliability'):
            raise ValueError(f"[SGA] EXCHANGE 는 none|guided|reliability 이어야 한다 (got {exchange!r}).")
        if self.res_gate not in ('none', 'sensor_softmax', 'reliability'):
            raise ValueError(f"[SGA] RES_GATE 는 none|sensor_softmax|reliability 이어야 한다 (got {res_gate!r}).")
        if self.rel_head not in ('none', 'private'):
            raise ValueError(f"[SGA] REL_HEAD 는 none|private 이어야 한다 (got {rel_head!r}).")
        if self.rel_input not in ('none', 'raw'):
            raise ValueError(f"[SGA] REL_INPUT 는 none|raw 이어야 한다 (got {rel_input!r}).")
        if self.rel_input == 'raw' and self.rel_head == 'none':
            raise ValueError('[SGA] REL_INPUT=raw 는 REL_HEAD=private 를 요구한다.')
        if (self.exchange == 'reliability' or self.res_gate == 'reliability') and self.rel_head == 'none':
            raise ValueError('[SGA] 신뢰도 교환·게이트는 REL_HEAD=private 를 요구한다.')
        if self.guide not in ('side', 'self', 'side_private'):
            raise ValueError(f"[SGA] GUIDE 는 side|self|side_private 이어야 한다 (got {guide!r}).")
        if self.pass_mode not in ('offsets', 'values'):
            raise ValueError(f"[SGA] PASS 는 offsets|values 이어야 한다 (got {pass_mode!r}).")
        if self.pass_mode == 'values' and self.guide != 'side':
            raise ValueError("[SGA] PASS: values 는 GUIDE: side 만 허용한다.")
        if self.offset_head not in ('shared', 'per_sensor'):
            raise ValueError(f"[SGA] OFFSET_HEAD 는 shared|per_sensor 이어야 한다 "
                             f"(got {offset_head!r}).")
        if (self.offset_head == 'per_sensor' or self.guide_weights) and \
                (self.guide != 'side' or self.pass_mode != 'offsets'):
            raise ValueError("[SGA] OFFSET_HEAD: per_sensor 또는 GUIDE_WEIGHTS=true 는 "
                             "GUIDE: side 와 PASS: offsets 만 허용한다.")
        if self.guide_contrast and (self.guide != 'side' or self.pass_mode != 'offsets'):
            raise ValueError("[SGA] GUIDE_CONTRAST=true 는 GUIDE: side 와 "
                             "PASS: offsets 만 허용한다.")
        self.modal_indices = (tuple(range(self.num_modalities)) if modal_indices is None
                              else tuple(int(i) for i in modal_indices))
        self.n_weight_ch = 3 * len(self.modal_indices) if self.guide_weights else 0
        self.n_contrast_ch = 2 * len(self.modal_indices) if self.guide_contrast else 0
        self.uses_stem = (self.guide != 'self')
        self.use_sel = (self.guide == 'side')   # values(guide=side 강제) 포함
        if self.guide == 'side_private' and \
                self.modal_indices != tuple(range(self.num_modalities)):
            # side_private 는 센서마다 자기 pj 가 필요하다 — stem(hires modal) 이 전 센서를
            # 덮지 않으면 적용 시 pj 가 없다. 조용한 실패 대신 막는다.
            raise ValueError(
                "[SGA] GUIDE: side_private 는 HIRES_ADAPTER.MODALS 가 전 센서를 덮어야 "
                f"한다(modal_indices={self.modal_indices}, num_modalities={self.num_modalities}).")

        # [SGA-APPLY] 어댑터를 거는 센서 인덱스. None → 전 센서. 걸지 않는 센서에는
        # up/down 파라미터를 만들지 않아(빈 ModuleList) 그 센서 특징을 건드리지 않는다.
        # 전 센서(None=tuple(range(n)))일 때는 모듈 생성 순서·난수 소비가 지금과 같다.
        if apply_indices is None:
            self.apply_indices = tuple(range(self.num_modalities))
        else:
            _ai = [int(i) for i in apply_indices]
            if len(_ai) == 0:
                raise ValueError("[SGA] apply_indices 가 빈 값이다 — 최소 한 센서는 걸어야 한다.")
            if len(set(_ai)) != len(_ai):
                raise ValueError(f"[SGA] apply_indices 에 중복이 있다 (got {tuple(apply_indices)!r}).")
            for i in _ai:
                if not (0 <= i < self.num_modalities):
                    raise ValueError(
                        f"[SGA] apply_indices 의 인덱스 {i} 가 범위 밖이다 "
                        f"(num_modalities={self.num_modalities}).")
            self.apply_indices = tuple(sorted(_ai))

        if (self.exchange != 'none' or self.res_gate != 'none' or self.rel_head != 'none') and (
                self.offset_head != 'per_sensor' or self.guide != 'side'
                or self.pass_mode != 'offsets' or len(self.apply_indices) < 2):
            raise ValueError("[SGA] EXCHANGE/RES_GATE 는 OFFSET_HEAD=per_sensor, "
                             "GUIDE=side, PASS=offsets, 적용 센서 2개 이상만 허용한다.")
        if self.rel_head != 'none' and not set(self.apply_indices) <= set(self.modal_indices):
            # 신뢰도 머리는 센서 자신의 구조 특징(pj)을 입력으로 쓴다. stem 이 그 센서를 덮지 않으면
            # 첫 forward 에서야 인덱스 오류가 난다. 생성 시점에 막는다.
            raise ValueError(
                "[SGA] REL_HEAD 는 적용 센서가 모두 HIRES_ADAPTER.MODALS 에 들어 있어야 한다"
                f"(apply_indices={tuple(self.apply_indices)}, modal_indices={tuple(self.modal_indices)}).")
        A = len(self.apply_indices)
        self._ch_route = slice(27, 27 + A - 1) if self.exchange == 'guided' else None
        self._ch_borrow = (27 + A - 1) if self.exchange == 'guided' else None
        self._ch_gate = (27 + A if self.exchange == 'guided' else 27) if self.res_gate == 'sensor_softmax' else None

        C, DIM = self.embed_dim, self.dim
        # 센서 전용 up 투영 U[s][k] — GELU(LN2d(Y)) 뒤 DIM→C, weight·bias 0(초기 잔차 0).
        # 걸지 않는 센서 자리에는 빈 nn.ModuleList() 를 둬 파라미터·state_dict 키가 없다.
        self.up = nn.ModuleList(
            (nn.ModuleList(self._make_up(DIM, C) for _ in range(4))
             if s in self.apply_indices else nn.ModuleList())
            for s in range(self.num_modalities))
        # 지점별 학습 스칼라 alpha[k], 초기값 1.0.
        self.alpha = nn.Parameter(torch.ones(4))

        if self.pass_mode == 'offsets':
            # 센서 전용 down 투영 D[s][k] = LN(X) → C→DIM.
            self.down = nn.ModuleList(
                (nn.ModuleList(
                    nn.Sequential(LayerNorm2d(C), nn.Conv2d(C, DIM, 1))
                    for _ in range(4))
                 if s in self.apply_indices else nn.ModuleList())
                for s in range(self.num_modalities))
            # 오프셋·변조 예측 conv P[k] — 기본 출력 27, 0 초기화.
            p_in = ((DIM if self.guide == 'self' else self.struct_dim)
                    + self.n_weight_ch + self.n_contrast_ch)
            p_out = 27 + (A if self.exchange == 'guided' else 0) + (
                1 if self.res_gate == 'sensor_softmax' else 0)
            if self.offset_head == 'shared':
                self.P = nn.ModuleList(nn.Conv2d(p_in, p_out, 3, padding=1) for _ in range(4))
                heads = self.P
            else:
                self.P = nn.ModuleList(
                    (nn.ModuleList(nn.Conv2d(p_in, p_out, 3, padding=1) for _ in range(4))
                     if s in self.apply_indices else nn.ModuleList())
                    for s in range(self.num_modalities))
                heads = (conv for per_sensor in self.P for conv in per_sensor)
            for conv in heads:
                nn.init.constant_(conv.weight.data, 0.0)
                nn.init.constant_(conv.bias.data, 0.0)
            # 센서 공유 변형 커널 W[k] — (DIM,DIM,3,3), 보통 conv 처럼 kaiming 초기화.
            self.W = nn.ParameterList(
                nn.Parameter(torch.empty(DIM, DIM, 3, 3)) for _ in range(4))
            for w in self.W:
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            self.Gv = None
            self.conv3x3 = None
        else:   # values — 곁가지 값 주입(대조군). D·P·W 는 만들지 않는다.
            self.down = None
            self.P = None
            self.W = None
            self.Gv = nn.ModuleList(nn.Conv2d(self.struct_dim, DIM, 1) for _ in range(4))
            self.conv3x3 = nn.ModuleList(nn.Conv2d(DIM, DIM, 3, padding=1) for _ in range(4))

        # 구조 특징 접기(side·side_private·values). self 모드는 만들지 않는다.
        self.fold = (_StructureFold(hires_dim, self.struct_dim,
                                    n_sensors=len(self.modal_indices),
                                    use_sel=self.use_sel, norm=norm)
                     if self.uses_stem else None)

        # 분석용 stash(평가 모드에서만, grad 없이). set_guidance 가 매 forward 초기화한다.
        self._last_sel: Optional[List[torch.Tensor]] = None
        self._last_offset_absmean: Optional[List] = None
        self.stash_guidance = False
        self._last_om: Optional[Dict] = None
        self._last_contrast: Optional[torch.Tensor] = None
        self._last_route: Optional[Dict] = None
        self._last_gate: Optional[Dict] = None
        self._last_rel: Optional[torch.Tensor] = None
        self._last_mixw: Optional[Dict] = None
        self._xchg_off = False
        self._gate_off = False
        if self.exchange != 'none':
            if self.exchange == 'guided':
                self.xchg_gain = nn.Parameter(torch.zeros(4))
        # 새 모듈은 기존 모듈의 생성이 끝난 뒤에만 등록한다.
        if self.rel_head != 'none':
            g_in = self.struct_dim + self.n_weight_ch + self.n_contrast_ch
            self.R = nn.ModuleList(
                (nn.Sequential(nn.Conv2d(g_in + self.struct_dim, 32, 3, padding=1),
                               nn.GELU(), nn.Conv2d(32, 4, 1))
                 if s in self.apply_indices else nn.ModuleList())
                for s in range(self.num_modalities))
            for s in self.apply_indices:
                nn.init.zeros_(self.R[s][2].weight)
                nn.init.constant_(self.R[s][2].bias, 2.0)
            if self.rel_input == 'raw':
                self.Rraw = nn.ModuleList(
                    (nn.Sequential(nn.Conv2d(4, 16, 3, padding=1),
                                   nn.GELU(), nn.Conv2d(16, 4, 1))
                     if s in self.apply_indices else nn.ModuleList())
                    for s in range(self.num_modalities))
                for s in self.apply_indices:
                    nn.init.zeros_(self.Rraw[s][2].bias)
        if self.exchange == 'reliability':
            self.rel_self_bias = nn.Parameter(torch.full((4,), float(rel_self_bias)))
            self.rel_sharp = nn.Parameter(torch.full((4,), float(rel_sharp)))
        if self.res_gate == 'reliability':
            self.rel_gate_sharp = nn.Parameter(torch.ones(4))
        self._rel_mode = None
        self._rel_oracle_missing = frozenset()
        self._route_oracle_missing = None
        self._rel_train = None
        self.restore = False

    @staticmethod
    def _make_up(dim_in: int, dim_out: int) -> nn.Module:
        seq = nn.Sequential(LayerNorm2d(dim_in), nn.GELU(), nn.Conv2d(dim_in, dim_out, 1))
        nn.init.constant_(seq[2].weight.data, 0.0)   # U zero-init → 초기 잔차 0(off 등가)
        nn.init.constant_(seq[2].bias.data, 0.0)
        return seq

    def _reset_stash(self):
        self._last_sel = None
        self._last_offset_absmean = None
        self._last_om = None
        self._last_contrast = None
        self._last_route = None
        self._last_gate = None
        self._last_rel = None
        self._last_mixw = None

    def reliability(self, guidance: Dict, target_hw) -> torch.Tensor:
        cache = guidance['cache']
        if 'rel' in cache:
            return cache['rel']
        G = self._guide_side(guidance, target_hw).detach()
        if self.rel_input == 'raw':
            raw_cache = cache.setdefault('raw_stats', {})
            rho_rows = []
            for s in self.apply_indices:
                if s not in raw_cache:
                    raw = guidance['raw'][s]
                    raw_cache[s] = self._raw_stats(raw, target_hw, guidance.get('patch', 16))
                inp = torch.cat([G, self._structure_private(
                    guidance, self.modal_indices.index(s), target_hw).detach()], dim=1)
                rho_rows.append(self.R[s](inp) + self.Rraw[s](raw_cache[s].to(G.dtype)))
            rho = torch.stack(rho_rows, dim=1)
        else:
            rho = torch.stack([
                self.R[s](torch.cat([
                    G, self._structure_private(guidance, self.modal_indices.index(s), target_hw).detach()
                ], dim=1)) for s in self.apply_indices], dim=1)
        if not self.training and self._rel_mode == 'uniform':
            rho = torch.zeros_like(rho)
        elif not self.training and self._rel_mode == 'oracle':
            rho = torch.stack([torch.full_like(rho[:, p], -6.0 if s in self._rel_oracle_missing else 6.0)
                               for p, s in enumerate(self.apply_indices)], dim=1)
        cache['rel'] = rho
        if self.training:
            self._rel_train = rho
        elif self.stash_guidance:
            self._last_rel = rho.detach().float()
        return rho

    @staticmethod
    def _raw_stats(x: torch.Tensor, target_hw, patch: int = 16) -> torch.Tensor:
        """원 입력의 패치 통계와 표본 전체의 신호 유무를 요약한다."""
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            pool = lambda v: F.avg_pool2d(v, kernel_size=patch, stride=patch)
            occupancy = pool((x.abs().amax(dim=1, keepdim=True) > 1e-6).float())
            mean = pool(x).mean(dim=1, keepdim=True)
            mean_sq = pool(x.square()).mean(dim=1, keepdim=True)
            std = (mean_sq - mean.square()).clamp_min(0).sqrt()
            absmean = pool(x.abs()).mean(dim=1, keepdim=True)
            std = (std / (std.mean(dim=(-2, -1), keepdim=True) + 1e-6)).clamp(0, 4)
            absmean = (absmean / (absmean.mean(dim=(-2, -1), keepdim=True) + 1e-6)).clamp(0, 4)
            present = (x.abs().amax(dim=(1, 2, 3), keepdim=True) > 1e-6).float()
            present = present.expand_as(occupancy)
            stats = torch.cat([occupancy, std, absmean, present], dim=1)
            if stats.shape[-2:] != tuple(target_hw):
                stats = F.adaptive_avg_pool2d(stats, target_hw)
            return stats

    def _deform(self, inp: torch.Tensor, offset: torch.Tensor, weight: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """autocast 를 끄고 float32 로 deform_conv2d(bf16 미지원 대비). 결과는 원 dtype."""
        dt = inp.dtype
        with torch.autocast(device_type=inp.device.type, enabled=False):
            out = deform_conv2d(inp.float(), offset.float(), weight.float(),
                                bias=None, stride=(1, 1), padding=(1, 1),
                                dilation=(1, 1), mask=mask.float())
        return out.to(dt)

    def _structure_side(self, guidance: Dict, target_hw) -> torch.Tensor:
        """side: 센서 축 가중합 구조 특징 S(모든 센서 공유). guidance 에 캐시한다."""
        cache = guidance['cache']
        if 'S' in cache:
            return cache['S']
        per_level_pj = guidance['pj']                 # 레벨 4개 × 센서 n개
        mixed, sel_weights = self.fold.mix_levels(
            per_level_pj[:3], keep_weights=self.guide_weights)
        S = self.fold(mixed, target_hw)
        if sel_weights is not None and not self.training:  # 평가 때만 stash
            self._last_sel = sel_weights
        cache['S'] = S
        if self.guide_weights:
            Wg = torch.cat([
                F.adaptive_avg_pool2d(float(w_k.shape[1]) * w_k - 1.0, target_hw)
                for w_k in sel_weights], dim=1)
            cache['G'] = torch.cat([S, Wg.to(S.dtype)], dim=1)
        return S

    def _contrast_shares(self, per_level_pj: List[List[torch.Tensor]], target_hw
                         ) -> torch.Tensor:
        """c2·c3 의 센서별 3×3 국소 대비를 정규화한다(파라미터·gradient 없음)."""
        with torch.no_grad(), torch.autocast(
                device_type=per_level_pj[1][0].device.type, enabled=False):
            outs = []
            for k in (1, 2):
                maps = []
                for p in per_level_pj[k]:
                    p = p.detach().float()
                    mu = F.avg_pool2d(p, 3, 1, 1, count_include_pad=False)
                    var = (F.avg_pool2d(p * p, 3, 1, 1, count_include_pad=False)
                           - mu * mu).clamp_min(0)
                    c = var.mean(1, keepdim=True).sqrt()
                    maps.append(F.adaptive_avg_pool2d(c, target_hw))
                C = torch.cat(maps, dim=1)
                share = C / (C.sum(dim=1, keepdim=True) + 1e-6)
                outs.append(float(C.shape[1]) * share - 1.0)
            return torch.cat(outs, dim=1)

    def _guide_side(self, guidance: Dict, target_hw) -> torch.Tensor:
        """오프셋 머리 안내 G 를 forward 당 한 번 만들고 캐시한다."""
        S = self._structure_side(guidance, target_hw)
        cache = guidance['cache']
        if not self.guide_contrast:
            return cache['G'] if self.guide_weights else S
        if 'Cg' not in cache:
            Cg = self._contrast_shares(guidance['pj'], target_hw)
            cache['Cg'] = Cg
            cache['G'] = torch.cat([cache['G'] if self.guide_weights else S,
                                    Cg.to(S.dtype)], dim=1)
            if not self.training:
                self._last_contrast = Cg
        return cache['G']

    def _structure_private(self, guidance: Dict, pos: int, target_hw) -> torch.Tensor:
        """side_private: 센서 자신의 pj 만 접는다. 센서 위치별로 캐시한다."""
        cache = guidance['cache'].setdefault('Spriv', {})
        if pos in cache:
            return cache[pos]
        per_level_pj = guidance['pj']
        mixed = [per_level_pj[k][pos] for k in range(3)]
        S = self.fold(mixed, target_hw)
        cache[pos] = S
        return S

    def applies_to(self, modality_idx: int) -> bool:
        """어댑터가 이 센서(modality_idx)에 잔차를 더하는가."""
        return int(modality_idx) in self.apply_indices

    def apply(self, X: torch.Tensor, modality_idx: int, k: int,
              guidance: Optional[Dict]) -> torch.Tensor:
        """X(B,C,h,w) 패치 토큰 맵에 지점 k·센서 modality_idx 의 잔차를 더해 돌려준다."""
        if modality_idx not in self.apply_indices:
            return X                              # 걸지 않는 센서: 무계산·구조 캐시 불변
        h, w = int(X.shape[-2]), int(X.shape[-1])
        if self.pass_mode == 'offsets':
            B_s = self.down[modality_idx][k](X)               # (B, DIM, h, w)
            if self.guide == 'self':
                G = B_s
            elif self.guide == 'side':
                G = self._guide_side(guidance, (h, w))
            else:   # side_private
                pos = self.modal_indices.index(modality_idx)
                G = self._structure_private(guidance, pos, (h, w))
            if self.res_gate == 'sensor_softmax':
                # 같은 지점의 모든 센서 머리를 한 번만 계산한다. G 는 백본 X 와 무관하다.
                heads = guidance['cache'].setdefault('heads', {})
                if k not in heads:
                    heads[k] = {s: self.P[s][k](G) for s in self.apply_indices}
                om = heads[k][modality_idx]
            else:
                om = (self.P[k](G) if self.offset_head == 'shared'
                      else self.P[modality_idx][k](G))
            offset = om[:, :18]
            mask = 2.0 * torch.sigmoid(om[:, 18:27])
            Z = B_s
            if self.exchange == 'reliability' and not self._xchg_off and guidance.get('src') is not None:
                rho = self.reliability(guidance, (h, w))[:, :, k]
                u = (rho.detach() if self.rel_detach else rho).clamp(-6.0, 6.0)
                ps = self.apply_indices.index(modality_idx)
                onehot = F.one_hot(torch.tensor(ps, device=X.device), len(self.apply_indices)).to(u.dtype)
                logits = self.rel_sharp[k] * u + self.rel_self_bias[k] * onehot[None, :, None, None]
                weights = F.softmax(logits, dim=1).to(B_s.dtype)
                codes = guidance['cache'].setdefault('codes', {})
                Z = weights[:, ps:ps+1] * B_s
                for pj, sensor in enumerate(self.apply_indices):
                    if sensor == modality_idx:
                        continue
                    key = (sensor, k)
                    if key not in codes:
                        source = guidance['src'][sensor][k]
                        if source.shape[-2:] != X.shape[-2:]:
                            raise ValueError(f"[SGA] src[{sensor}][{k}] 공간 크기 {tuple(source.shape[-2:])} 가 입력 {tuple(X.shape[-2:])} 와 다르다.")
                        codes[key] = self.down[sensor][k](source.detach().to(device=X.device, dtype=X.dtype))
                    Z = Z + weights[:, pj:pj+1] * codes[key]
                if not self.training and self.stash_guidance:
                    if self._last_mixw is None:
                        self._last_mixw = {}
                    self._last_mixw[(int(modality_idx), int(k))] = weights.detach().float()
            elif self.exchange == 'guided' and not self._xchg_off and guidance.get('src') is not None:
                src = guidance['src']
                others = [s for s in self.apply_indices if s != modality_idx]
                a = F.softmax(om[:, self._ch_route], dim=1)
                borrow = 2.0 * torch.sigmoid(om[:, self._ch_borrow:self._ch_borrow + 1])
                if self._route_oracle_missing is not None:
                    keep = a.new_tensor([float(s not in self._route_oracle_missing) for s in others])[None, :, None, None]
                    masked = a * keep
                    a = torch.where(masked.sum(dim=1, keepdim=True) > 0,
                                    masked / masked.sum(dim=1, keepdim=True).clamp_min(1e-12), a)
                    if modality_idx in self._route_oracle_missing:
                        borrow = torch.full_like(borrow, 2.0)
                codes = guidance['cache'].setdefault('codes', {})
                mix = None
                for pos, sensor in enumerate(others):
                    key = (sensor, k)
                    if key not in codes:
                        source = src[sensor][k]
                        if source.shape[-2:] != X.shape[-2:]:
                            raise ValueError(
                                f"[SGA] src[{sensor}][{k}] 공간 크기 {tuple(source.shape[-2:])}"
                                f" 가 입력 {tuple(X.shape[-2:])} 와 다르다.")
                        codes[key] = self.down[sensor][k](
                            source.detach().to(device=X.device, dtype=X.dtype))
                    term = a[:, pos:pos + 1].to(codes[key].dtype) * codes[key]
                    mix = term if mix is None else mix + term
                Z = B_s + self.xchg_gain[k].to(B_s.dtype) * borrow.to(B_s.dtype) * mix
                if not self.training and self.stash_guidance:
                    if self._last_route is None:
                        self._last_route = {}
                    self._last_route[(int(modality_idx), int(k))] = (
                        a.detach().float(), borrow.detach().float())
            Y = self._deform(Z, offset, self.W[k], mask)    # (B, DIM, h, w)
            if not self.training:                             # 분석용 stash(eval)
                if self.stash_guidance:
                    if self._last_om is None:
                        self._last_om = {}
                    self._last_om[(int(modality_idx), int(k))] = om.detach().float()
                if self._last_offset_absmean is None:
                    self._last_offset_absmean = [None, None, None, None]
                self._last_offset_absmean[k] = float(offset.detach().abs().mean())
        else:   # values — 곁가지 값 주입
            S = self._structure_side(guidance, (h, w))
            Y = self.conv3x3[k](self.Gv[k](S))                # (B, DIM, h, w)
        upd = self.up[modality_idx][k](Y)                     # (B, C, h, w)
        if self.res_gate != 'none':
            if self._gate_off:
                gate = torch.ones_like(upd[:, :1])
            elif self.res_gate == 'reliability':
                rho = self.reliability(guidance, (h, w))[:, :, k]
                u = (rho.detach() if self.rel_detach else rho).clamp(-6.0, 6.0)
                gates = float(len(self.apply_indices)) * F.softmax(self.rel_gate_sharp[k] * u, dim=1)
                gate = gates[:, self.apply_indices.index(modality_idx):self.apply_indices.index(modality_idx)+1].to(upd.dtype)
            else:
                logits = torch.stack([
                    guidance['cache']['heads'][k][s][:, self._ch_gate:self._ch_gate + 1]
                    for s in self.apply_indices], dim=1)
                gates = float(len(self.apply_indices)) * F.softmax(logits, dim=1)
                gate = gates[:, self.apply_indices.index(modality_idx)].to(upd.dtype)
            if not self.training and self.stash_guidance:
                if self._last_gate is None:
                    self._last_gate = {}
                self._last_gate[(int(modality_idx), int(k))] = gate.detach().float()
            out = X + self.alpha[k].to(upd.dtype) * gate * upd
        else:
            out = X + self.alpha[k].to(upd.dtype) * upd
        if (self.restore and self.training and guidance is not None
                and guidance.get('clean') is not None and guidance.get('rel_target') is not None
                and guidance['clean'][modality_idx] is not None):
            tgt = guidance['clean'][modality_idx][k]
            if tgt.shape[-2:] != out.shape[-2:]:
                raise ValueError('[SGA] 복원 목표와 출력의 공간 크기가 다르다.')
            ps = self.apply_indices.index(modality_idx)
            m = (guidance['rel_target'][:, ps, k:k+1] < 0.5).float()
            if m.sum() > 0:
                cosd = 1 - F.cosine_similarity(out.float(), tgt.float(), dim=1, eps=1e-6)
                term = (cosd.unsqueeze(1) * m).sum() / m.sum().clamp_min(1.0)
                guidance['cache'].setdefault('restore', []).append(term)
        return out
