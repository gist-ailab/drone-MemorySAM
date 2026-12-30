"""P34-ReliaDINO — DINOv3-RBMA multimodal semantic segmentation (card A).

ReliaDINO = FrozenViTEncoder (shared frozen DINOv3/DINOv2 ViT, per-modality
LoRA) -> ReliabilityGatedFusion (cross-modal memory-style attention, RBMA-v2
bias + competence gate) -> SimpleFPN on the FUSED stride-16 map -> light
query-free conv head to num_classes at stride 4 (Mask2Former-lite is a staged
TODO — speed first; the head is deliberately dumb so backbone/fusion effects
are readable).

Trainer contract (compatible with the P24+ gate_loss_data pattern):
  training : forward(inputs, multimask_output, gt_mask) ->
             (logits(B,K,H,W), m_feat(B,C,H/4,W/4), gate_loss_data: dict)
  eval     : forward(inputs, multimask_output) -> (logits, m_feat)
so `output, _ = model(images, True)` (val_mm_sam.evaluate) works unchanged.
No SAM2 imports anywhere in this package.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import p44 as P44
from . import p46 as P46
from . import p47 as P47
from . import p52 as P52
from .boundary_refine import BoundaryRefine
from .cmlc import CrossModalLoRACoupling
from .classtoken import ClassTokenLiteHead
from .detail_branch import DetailStem
from .hires_adapter import HiResAdapter
from .sga import StructureGuidedAdapter
from semseg.datasets.degrade import OP_NAMES
from .encoder import FrozenViTEncoder, SimpleFPN, LayerNorm2d
from .fusion import ReliabilityGatedFusion, XAttnTrunk, MeanFusionTrunk, ce_ignore255
from .m2f_head import MaskQueryLiteHead
from .panoptic_head import MaskClsHead

# [PQ] Cityscapes/MUSES 19-class trainId space. The thing set is not a guess:
# third_party/MUSES/MUSES/AUPQ/uncertainty_aware_panoptic_quality.py declares
# THINGS = (24,25,26,27,28,31,32,33) in Cityscapes *labelIds*, which is exactly
# person/rider/car/truck/bus/train/motorcycle/bicycle = trainIds 11..18, and
# STUFF = (7,8,11,12,13,17,19,20,21,22,23) = trainIds 0..10.
CITYSCAPES_TRAINIDS = tuple(range(19))
CITYSCAPES_THING_TRAINIDS = (11, 12, 13, 14, 15, 16, 17, 18)


def _sga_rel_target(labels, apply_indices, hw):
    """Degrader 라벨에서 적용 센서 순서의 위치별 신뢰도 목표를 만든다."""
    with torch.no_grad():
        mask = labels['mask16'][:, apply_indices].float()
        b, a, h, w = mask.shape
        if (h, w) != tuple(hw):
            mask = F.interpolate(mask.reshape(b*a, 1, h, w), size=hw, mode='nearest').reshape(b, a, *hw)
        presence = labels['presence'][:, apply_indices]
        severity = labels['severity'][:, apply_indices]
        op = labels['op'][:, apply_indices]
        structural = {OP_NAMES.index(n) for n in ('patch_drop', 'depth_hole', 'lidar_beamdrop',
                                                   'region_conflict', 'specular_glare')}
        is_struct = torch.zeros_like(op, dtype=torch.bool)
        for idx in structural:
            is_struct |= op == idx
        target = torch.where(is_struct[..., None, None], 1.0-mask,
                             1.0-severity[..., None, None]*mask)
        target = torch.where((op == 0)[..., None, None], torch.ones_like(target), target)
        target = torch.where((presence < 0.5)[..., None, None], torch.zeros_like(target), target)
        return target.clamp(0, 1).unsqueeze(2).expand(-1, -1, 4, -1, -1).contiguous()


def _sga_rel_target_featdist(src, clean, apply_indices, tau, labels=None):
    if tau <= 0:
        raise ValueError('[SGA] REL_TAU 는 양수여야 한다.')
    with torch.no_grad():
        rows = []
        for i in apply_indices:
            slots = []
            for k in range(4):
                if clean[i] is None:
                    t = torch.ones_like(src[i][k][:, 0].float())
                else:
                    if src[i][k].shape != clean[i][k].shape:
                        raise ValueError('[SGA] featdist 특징 크기가 다르다.')
                    d = 1 - F.cosine_similarity(src[i][k].float(), clean[i][k].float(), dim=1)
                    t = torch.exp(-d / tau)
                    t = torch.where((src[i][k] == clean[i][k]).all(dim=1),
                                    torch.ones_like(t), t)
                    if labels is not None:
                        damaged = ((labels['presence'][:, i] < 0.5) | (labels['op'][:, i] != 0))
                        t = torch.where(damaged[:, None, None], t, torch.ones_like(t))
                slots.append(t.clamp(0, 1))
            rows.append(torch.stack(slots, dim=1))
        return torch.stack(rows, dim=1)


def _sga_rel_target_hybrid(src, clean, apply_indices, tau, labels, hw, raw, raw_clean, patch):
    """특징 거리 목표에 실제 입력 변화율로 구조적 손상 상한을 적용한다."""
    with torch.no_grad():
        target = _sga_rel_target_featdist(src, clean, apply_indices, tau, labels)
        op = labels['op'][:, apply_indices]
        structural = {OP_NAMES.index(n) for n in ('patch_drop', 'depth_hole',
                                                   'lidar_beamdrop', 'region_conflict',
                                                   'specular_glare')}
        is_struct = torch.zeros_like(op, dtype=torch.bool)
        for idx in structural:
            is_struct |= op == idx
        changes = []
        for i in apply_indices:
            if raw_clean is None or raw_clean[i] is None:
                changes.append(torch.zeros_like(target[:, 0, 0]))
                continue
            num = F.avg_pool2d((raw[i].float() - raw_clean[i].float()).abs().sum(1, keepdim=True),
                               patch, patch)
            den = F.avg_pool2d(raw_clean[i].float().abs().sum(1, keepdim=True), patch, patch)
            change = (num / (den + 1e-6)).clamp(0, 1)
            change = torch.where(num >= den, torch.ones_like(change), change)
            change = torch.where(den < 1e-6, torch.zeros_like(change), change)
            if change.shape[-2:] != tuple(hw):
                change = F.adaptive_avg_pool2d(change, hw)
            changes.append(change[:, 0])
        ceiling = (1.0 - torch.stack(changes, dim=1)).unsqueeze(2)
        target = torch.where(is_struct[..., None, None, None],
                             torch.minimum(target, ceiling), target)
        absent = labels['presence'][:, apply_indices] < 0.5
        target = torch.where(absent[..., None, None, None], 0, target)
        return target.clamp(0, 1)


class FPNSegHead(nn.Module):
    """Light query-free head: upsample every pyramid level to stride 4, sum,
    two 3x3 conv blocks, 1x1 classifier. (GOOSE/SemanticFPN-style.)"""

    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, dim),
            nn.GELU(),
        )
        self.cls = nn.Conv2d(dim, num_classes, 1)

    def forward(self, pyramid: List[torch.Tensor]):
        tgt = pyramid[0].shape[-2:]                       # stride-4 level
        x = pyramid[0]
        for p in pyramid[1:]:
            x = x + F.interpolate(p, size=tgt, mode='bilinear', align_corners=False)
        feat = self.fuse(x)                               # (B, dim, H/4, W/4)
        return self.cls(feat), feat


class ReliaDINO(nn.Module):

    def __init__(self,
                 num_classes: int = 25,
                 modalities: Sequence[str] = ('img', 'depth', 'event', 'lidar'),
                 backbone: str = 'vit_large_patch16_dinov3',
                 backbone_fallback: str = 'vit_large_patch14_reg4_dinov2',
                 pretrained: bool = True,
                 img_size: int = 1024,
                 lora_r: int = 8,
                 lora_alpha: Optional[float] = None,
                 lora_mode: str = 'per_modal',       # [E-LORA] per_modal | shared | shared_residual
                 lora_shared_r: int = 8,             # [E-LORA] shared_residual 공유항 rank
                 lora_residual_r: int = 8,           # [E-LORA] shared_residual 모달별 잔차항 rank
                 lora_targets: Optional[Sequence[str]] = None,  # [E2] LoRA 타깃 확장(qkv|qkv_full|proj|fc1|fc2)
                 # [P56-C] state_routed 라우터(LORA_MODE=state_routed 일 때만 모듈·
                 # hook·RNG 를 만든다 — 그 외 모드는 아래 블록 전체가 no-op, byte-동일).
                 # BLOCK_FRAC→블록 k 의 토큰 출력(stop-grad)+센서 임베딩으로 α 를 만들어
                 # APPLY_FROM_BLOCK~ 블록의 공유/센서별 LoRA 를 토큰별 혼합한다.
                 lora_router_shared_r: int = 8,
                 lora_router_block_frac: float = 0.25,
                 lora_router_hidden: int = 64,
                 lora_router_per_token: bool = True,
                 lora_router_apply_from_block: int = 7,
                 fpn_dim: int = 256,
                 fusion_layers: int = 2,
                 fusion_heads: int = 8,
                 fusion_mlp_ratio: float = 4.0,
                 aux_hidden: int = 256,
                 attn_bias: bool = True,
                 lambda1_init: float = 1.0,
                 consistency_bias: bool = True,
                 lambda2_init: float = 0.5,
                 gate_enable: bool = True,
                 gate_tau: float = 0.25,
                 gate_entropy_reg: float = 0.0,
                 gate_entropy_floor: float = 0.5,
                 veto_floor: bool = True,
                 veto_thresh: float = 0.10,
                 veto_cap: float = 0.05,
                 calibrate: bool = True,
                 router_enable: bool = False,
                 router_anchor_lambda: float = 1.0,
                 router_reg_mode: str = 'decisive',
                 router_reg_lambda: float = 0.01,
                 router_alpha_init: float = 0.0,
                 router_hidden: int = 64,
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
                 class_token_enable: bool = False,
                 class_token_layers: int = 3,
                 class_token_dim: int = 256,
                 class_token_heads: int = 8,
                 class_token_mlp_ratio: float = 2.0,
                 class_token_beta_init: float = 0.0,
                 m2f_enable: bool = False,
                 m2f_num_queries: int = 100,
                 m2f_num_layers: int = 6,
                 m2f_dim: int = 256,
                 m2f_num_heads: int = 8,
                 m2f_mlp_ratio: float = 2.0,
                 m2f_beta_init: float = 0.0,
                 m2f_w_cls: float = 2.0,
                 m2f_w_bce: float = 5.0,
                 m2f_w_dice: float = 5.0,
                 m2f_no_obj_w: float = 0.1,
                 m2f_points: int = 12544,
                 m2f_deep_supervision: bool = True,
                 m2f_loss_w: float = 0.5,
                 m2f_src_modal: bool = False,
                 m2f_anchored: bool = False,
                 m2f_point_quota: int = 0,
                 p39_trunk_exp: bool = False,
                 p39_trunk_mode: str = 'linear',
                 p39_trunk_hidden: int = 256,
                 # [A/B trunk] MODEL.FUSION.TRUNK — 'gated_mlp'(기본, 기존 전
                 # 모델과 byte-동일) | 'xattn'(대칭 모달간 cross-attention)
                 # | 'mean'([N2] MLE-SAM 산술 평균 재현 baseline).
                 fusion_trunk: str = 'gated_mlp',
                 xattn_layers: int = 1,
                 xattn_heads: int = 8,
                 xattn_mlp_ratio: float = 4.0,
                 xattn_ls_init: float = 1.0,
                 xattn_gamma_init: float = 0.1,
                 p39_arbiter: bool = False,
                 p39_path_dropout_p: float = 0.25,
                 p39_router_ce_w: float = 0.4,
                 p391_vicreg: bool = False,
                 p391_vicreg_lvar: float = 0.1,
                 p391_vicreg_lcov: float = 0.01,
                 p391_vicreg_tokens: int = 2048,
                 p391_vicreg_lidar_w: float = 1.0,
                 p391_vicreg_other_w: float = 0.25,
                 p41_fcr: bool = False,
                 p41_fcr_lambda: float = 0.1,
                 p42_mask_img: bool = False,
                 p42_mask_frac: float = 0.5,
                 p42_mask_warmup_ep: int = 20,
                 p43_m2f_head: bool = False,
                 p43_lateral: bool = True,
                 p43_num_taps: int = 3,
                 p43_num_queries: int = 100,
                 p43_dec_layers: int = 6,
                 p43_dim: int = 256,
                 p43_num_heads: int = 8,
                 p43_mlp_ratio: float = 2.0,
                 p43_w_cls: float = 2.0,
                 p43_w_bce: float = 5.0,
                 p43_w_dice: float = 5.0,
                 p43_no_obj_w: float = 0.1,
                 p43_num_points: int = 12544,
                 p43_oversample: float = 3.0,
                 p43_importance: float = 0.75,
                 p43_deep_supervision: bool = True,
                 p43_lambda: float = 1.0,
                 p43_lambda_warmup_ep: int = 5,
                 p43_eval_head: bool = False,
                 p43_sem_source: str = 'pixel',
                 p43_thing_ids: Optional[Sequence[int]] = None,
                 # [E1] DINOv3 다중 레벨 탭 읽기 — P43 lateral 을 M2F 헤드와 분리한
                 # 단독 토글. taps_enable=False(기본)면 이 세 인자는 어떤 모듈도
                 # 만들지 않고 RNG 도 소비하지 않아 forward·state_dict 가 byte-동일.
                 # taps_layers 는 1-indexed 블록 번호(resolve_taps 규약: 24블록에서
                 # 24=마지막). taps_mode='per_modal'(기본)은 센서별 탭 투영을 FPN
                 # 레벨에서 합산, 'mean'은 P43 식 모달 평균 후 단일 투영.
                 taps_enable: bool = False,
                 taps_layers: Sequence[int] = (6, 12, 18, 24),
                 taps_mode: str = 'per_modal',
                 p44_local_mask: bool = False,
                 p44_mask_mode: str = 'rect',
                 p44_mask_frac: float = 0.5,
                 p44_mask_warmup_ep: int = 20,
                 p44_area_ratio: Sequence[float] = (0.1, 0.5),
                 p44_num_regions: Sequence[int] = (1, 3),
                 p44_coverage_dilate: int = 31,
                 p44_blob_grid: int = 16,
                 p44_blob_p: float = 0.5,
                 p44_hard_pixel_aux: bool = False,
                 p44_hard_pixel_w: float = 0.5,
                 p44_validity_renorm: bool = False,
                 p44_validity_dilate: int = 1,
                 p44_mutual_kl: bool = False,
                 p44_mkl_w: float = 0.5,
                 p44_mkl_t: float = 1.0,
                 p44_mkl_warmup_ep: int = 10,
                 p44_rel_corr: bool = False,
                 p44_rc_w: float = 0.1,
                 p44_rc_pairs: int = 2048,
                 p44_rc_mode: str = 'mse',
                 p44_rc_warmup_ep: int = 10,
                 p46_proto: bool = False,
                 p46_proto_dim_src: str = 'mfeat',
                 p46_proto_lambda: float = 0.1,
                 p46_proto_ema: float = 0.999,
                 p46_proto_temp: float = 0.1,
                 p46_proto_pixels: int = 4096,
                 p46_proto_warmup_ep: int = 5,
                 p46_proto_agree_lambda: float = 0.0,   # [E3] 센서 간 prototype 일치 항
                 p46_cm_enable: bool = False,           # [E4] 혼동 쌍 margin 손실
                 p46_cm_pairs='auto_val_k5',            # [E4] 'auto_val_k<k>' | [[a,b],...]
                 p46_cm_margin: float = 0.5,
                 p46_cm_lambda: float = 0.05,
                 p46_cm_val_images: int = 200,
                 p46_cm_source: str = 'proto',          # [E4] proto | logit
                 p46_cm_warmup_ep: int = 5,
                 p47_2_unibal: bool = False,
                 p47_2_lambda_u: float = 0.4,
                 p47_2_modals='all',
                 p47_2_head: str = 'linear',
                 p47_2_hidden: int = 256,
                 p47_2_warmup_ep: int = 0,
                 p47_2_gt_div: int = 4,
                 p47_2_reduce: str = 'mean',
                 p45_fogstyle: bool = False,
                 p45_prob: float = 0.5,
                 p45_sigma: float = 0.5,
                 p45_weight: float = 0.1,
                 p45_detach_clean: bool = True,
                 rca_enable: bool = False,
                 rca_p_max: float = 0.5,
                 rca_warmup_ep: int = 20,
                 rca_quantile: float = 0.3,
                 rca_alpha_min: float = 0.1,
                 rca_alpha_max: float = 0.5,
                 rca_readout_w: float = 0.5,
                 rca_buf_size: int = 512,
                 rca_min_fill: int = 128,
                 modal_dropout: bool = False,
                 modal_dropout_p: float = 0.3,
                 modal_dropout_targets: Sequence[int] = (0, 1),
                 modal_dropout_warmup_ep: int = 20,
                 # [P51] CMLC — ViT block 경계 cross-modal LoRA coupling (default OFF)
                 cmlc_enable: bool = False,
                 cmlc_layers: Sequence[int] = (6, 12, 18),
                 cmlc_rank: int = 16,
                 # [P52] adaptive 컨트롤러 (default OFF — off면 아래 블록이
                 # init RNG 스트림/파라미터/버퍼를 전혀 건드리지 않는다)
                 c3_adaptive: bool = False,
                 c3_adaptive_lambda_max: float = 0.1,
                 c3_adaptive_tau: float = 0.25,
                 c3_adaptive_momentum: float = 0.99,
                 c3_adaptive_warmup_ep: int = 5,
                 unibal_adaptive: bool = False,
                 unibal_adaptive_lambda_u_max: float = 0.4,
                 unibal_adaptive_cap: float = 2.0,
                 unibal_adaptive_momentum: float = 0.99,
                 unibal_adaptive_warmup_ep: int = 0,
                 unibal_adaptive_warmup_small: float = 0.05,
                 # [DETAIL_BRANCH] 고해상도 세부 가지 (default OFF — off면 아래
                 # 블록이 모듈/RNG/버퍼를 전혀 건드리지 않아 forward·state_dict 가
                 # baseline 과 byte-동일). detail_branch.py 참조.
                 detail_enable: bool = False,
                 detail_stem_dim: int = 32,
                 detail_levels: Sequence[int] = (4, 8),
                 detail_mode: str = 'shared_stem',
                 detail_gate_init: float = 0.1,
                 detail_input_norm: str = 'same',
                 detail_norm: str = 'gn',
                 # [BOUNDARY_REFINE/R1] depth 에지-prior FPN 정제 (default OFF —
                 # off면 아래 블록이 모듈/RNG/버퍼를 전혀 건드리지 않아 forward·
                 # state_dict 가 baseline 과 byte-동일). boundary_refine.py 참조.
                 brefine_enable: bool = False,
                 brefine_levels: Sequence[int] = (4,),
                 brefine_k_init: float = 10.0,
                 brefine_gamma_init: float = 0.1,
                 # [HIRES_ADAPTER] 고해상 경로 (default OFF — off면 아래 블록이
                 # 모듈/RNG/버퍼를 전혀 건드리지 않아 forward·state_dict 가 baseline
                 # 과 byte-동일). hires_adapter.py 참조.
                 hires_enable: bool = False,
                 hires_dim: int = 512,
                 hires_stem_dim: int = 64,
                 hires_mode: str = 'shared_stem',
                 hires_n_heads: int = 8,
                 hires_n_points: int = 4,
                 hires_deform_ratio: float = 0.5,
                 hires_cffn_ratio: float = 0.25,
                 hires_extra_extractors: int = 2,
                 hires_modals: Optional[Sequence[str]] = None,
                 hires_sensor_select: str = 'none',
                 # [SGA] 구조 안내 어댑터 (default OFF → 아래 블록이 모듈/RNG/버퍼를 전혀
                 # 건드리지 않아 forward·state_dict 가 baseline 과 byte-동일). sga.py 참조.
                 sga_enable: bool = False,
                 sga_guide: str = 'side',
                 sga_pass: str = 'offsets',
                 sga_placement: str = 'inblock',
                 sga_dim: int = 32,
                 sga_struct_dim: int = 128,
                 sga_apply_modals: Optional[Sequence[str]] = None,
                 sga_offset_head: str = 'shared',
                 sga_guide_weights: bool = False,
                 sga_guide_contrast: bool = False,
                 sga_exchange: str = 'none',
                 sga_res_gate: str = 'none',
                 sga_rel_head: str = 'none', sga_rel_sup_w: float = 0.0,
                 sga_rel_target: str = 'label', sga_rel_tau: float = 0.3,
                 sga_rel_input: str = 'none',
                 sga_rel_detach: bool = True, sga_rel_self_bias: float = 4.0,
                 sga_rel_sharp: float = 1.0, sga_restore_w: float = 0.0,
                 # [P54-QAF] 품질 인지 융합 (default OFF → 융합이 QualityHead·self-attn
                 # 층을 만들지 않아 forward·state_dict 가 QAF 미도입본과 byte-동일).
                 qaf_enable: bool = False,
                 qaf_mask_modals: Optional[Sequence] = None,
                 qaf_self_attn: bool = True,
                 qaf_key_mask: bool = True,
                 qaf_weighted_mean: bool = True,
                 qaf_head_hidden: int = 256,
                 qaf_eps: float = 1e-4,
                 qaf_detach_mask: bool = False,
                 # [P55] 무감독 다중블록 모달 게이트 (default OFF → 아래 블록이 모듈/hook/
                 # RNG 를 전혀 만들지 않고 fusion 도 QAF 미도입본과 byte-동일).
                 p55_enable: bool = False,
                 p55_fractions: Sequence[float] = (0.1, 0.25, 0.5),
                 p55_hidden: int = 64,
                 p55_r_floor: float = 0.05,
                 p55_init_bias: float = 3.0,
                 p55_use_agreement: bool = True,
                 p55_mask_modals: Optional[Sequence] = None,   # None → 전 모달
                 p55_key_mask: bool = True,
                 p55_weighted_mean: bool = True,
                 p55_self_attn: bool = False,
                 p55_var_w: float = 0.0,        # anti-collapse 분산 floor 가중 (0=off)
                 p55_var_floor: float = 0.05,   # r 공간 std 하한(이하이면 벌점)
                 # [P56-B] 거리 조건화 교차 attention (기본 OFF → byte-동일)
                 range_bias_enable: bool = False,
                 range_bias_source: Sequence[str] = ('depth', 'lidar'),
                 range_bias_log_space: bool = True,
                 range_bias_init_lambda: float = 0.0,
                 range_bias_init_sigma: float = 1.0,
                 range_bias_per_head: bool = True,
                 range_bias_eps: float = 1e-3,
                 # [DRN-261222-02] 희소 센서 입력 진단 — 전용 희소 인코더 + 토큰 주입
                 # (default None → 아래 블록이 모듈/RNG 를 전혀 건드리지 않아 forward·
                 # state_dict 가 baseline 과 byte-동일). sparse_inject.py 참조.
                 sparse_inject: Optional[dict] = None,
                 # [DRN-261228-02] SPARSE_SPLAT — 희소 센서의 가까운 점 우선 모으기
                 # (default None → 아래 블록이 모듈/RNG 를 전혀 건드리지 않아 byte-동일).
                 sparse_splat: Optional[dict] = None,
                 # [DRN-261229-01] DEPTH_TOKENS — 희소 센서의 얕은 블록 토큰을 융합 입력에 더한다
                 # (default None → 모듈/RNG 를 건드리지 않아 byte-동일). depth_tokens.py 참조.
                 depth_tokens: Optional[dict] = None):
        super().__init__()
        self.modalities = list(modalities)
        self.num_modalities = len(self.modalities)
        self.num_classes = num_classes
        # [E1] 탭 토글 상태(off 기본 — 아래 블록이 모듈/RNG 를 건드리지 않는다).
        self.taps_enable = bool(taps_enable)
        self.taps_mode = 'mean'          # 실제 모드는 lateral 블록에서 확정

        # [E1] 탭 수집 소스: explicit 1-indexed 블록(taps_layers, resolve_taps
        # 규약으로 encoder 가 clamp·-1)이 있으면 그것을, 없고 P43.LATERAL 이면
        # P43 의 등간격 num_taps 를 준다. 둘 다 아니면 탭 없음(byte-동일).
        _e_tap_layers = list(taps_layers) if self.taps_enable else None
        _e_num_taps = 0 if self.taps_enable else (int(p43_num_taps) if p43_lateral else 0)
        self.encoder = FrozenViTEncoder(
            backbone=backbone, fallback=backbone_fallback, pretrained=pretrained,
            img_size=img_size, num_modalities=self.num_modalities,
            lora_r=lora_r, lora_alpha=lora_alpha,
            lora_mode=lora_mode, lora_shared_r=lora_shared_r,      # [E-LORA]
            lora_residual_r=lora_residual_r,
            lora_router_shared_r=lora_router_shared_r,             # [P56-C]
            lora_router_apply_from_block=lora_router_apply_from_block,
            lora_targets=lora_targets,                             # [E2]
            tap_layers=_e_tap_layers,                             # [E1]
            num_taps=_e_num_taps)                                 # [P43-T2/E1]
        dim = self.encoder.embed_dim
        # [P55] 무감독 다중블록 게이트. P55 가 켜지면 QAF 융합 경로(self-attn·key 마스크·
        # 가중 평균)를 그대로 쓰되 η̂ 는 P55Gate 가 공급하고 QualityHead 는 만들지 않는다.
        self.p55_enable = bool(p55_enable)
        if self.p55_enable and qaf_enable:
            raise ValueError(
                "[P55] MODEL.P55.ENABLE 와 MODEL.QAF.ENABLE 을 동시에 켤 수 없다 — "
                "둘 다 QAF 융합 경로의 η̂ 를 공급하려 다툰다. P55 는 QAF 를 끈 채로 쓴다.")
        _p55_mask = (list(p55_mask_modals) if p55_mask_modals is not None
                     else list(modalities))
        _eff_qaf_enable = bool(qaf_enable or self.p55_enable)
        _eff_qaf_mask = _p55_mask if self.p55_enable else qaf_mask_modals
        _eff_qaf_self_attn = p55_self_attn if self.p55_enable else qaf_self_attn
        _eff_qaf_key_mask = p55_key_mask if self.p55_enable else qaf_key_mask
        _eff_qaf_wmean = p55_weighted_mean if self.p55_enable else qaf_weighted_mean
        self.fusion = ReliabilityGatedFusion(
            dim=dim, num_classes=num_classes, num_modalities=self.num_modalities,
            num_layers=fusion_layers, num_heads=fusion_heads,
            mlp_ratio=fusion_mlp_ratio, aux_hidden=aux_hidden,
            attn_bias=attn_bias, lambda1_init=lambda1_init,
            consistency_bias=consistency_bias, lambda2_init=lambda2_init,
            gate_enable=gate_enable, gate_tau=gate_tau,
            gate_entropy_reg=gate_entropy_reg, gate_entropy_floor=gate_entropy_floor,
            veto_floor=veto_floor, veto_thresh=veto_thresh, veto_cap=veto_cap,
            calibrate=calibrate,
            router_enable=router_enable, router_anchor_lambda=router_anchor_lambda,
            router_reg_mode=router_reg_mode, router_reg_lambda=router_reg_lambda,
            router_alpha_init=router_alpha_init, router_hidden=router_hidden,
            cefr_enable=cefr_enable, cefr_hidden=cefr_hidden,
            cefr_morph_init=cefr_morph_init,
            cefr_anchor_posterior=cefr_anchor_posterior,
            cefr_lambda1=cefr_lambda1, cefr_lambda2_target=cefr_lambda2_target,
            cefr_lambda2_warmup_ep=cefr_lambda2_warmup_ep,
            cefr_reg_lambda=cefr_reg_lambda,
            cefr_entropy_floor=cefr_entropy_floor,
            cefr_hinge_reg=cefr_hinge_reg,
            # [P44-B2/V-1] peer 상호증류 손실 + presence 재정규화 (전부 default off)
            p44_mutual_kl=p44_mutual_kl, p44_mkl_w=p44_mkl_w,
            p44_mkl_t=p44_mkl_t, p44_mkl_warmup_ep=p44_mkl_warmup_ep,
            p44_rel_corr=p44_rel_corr, p44_rc_w=p44_rc_w,
            p44_rc_pairs=p44_rc_pairs, p44_rc_mode=p44_rc_mode,
            p44_rc_warmup_ep=p44_rc_warmup_ep,
            p44_validity_renorm=p44_validity_renorm,
            p44_export_train_aux=bool(p44_hard_pixel_aux or p45_fogstyle),
            # [P54-QAF] default off → 위 QualityHead·self-attn 미생성 = byte-동일
            # [P55] p55_enable 이면 _eff_qaf_* 가 QAF 융합 경로를 켜되 p55_supplies_pred
            #       로 QualityHead 를 만들지 않는다(η̂ 는 P55Gate 공급).
            qaf_enable=_eff_qaf_enable, qaf_mask_modals=_eff_qaf_mask,
            qaf_self_attn=_eff_qaf_self_attn, qaf_key_mask=_eff_qaf_key_mask,
            qaf_weighted_mean=_eff_qaf_wmean, qaf_head_hidden=qaf_head_hidden,
            qaf_eps=qaf_eps, qaf_detach_mask=qaf_detach_mask,
            qaf_modal_names=list(modalities),
            p55_supplies_pred=self.p55_enable,
            # [P56-B] 거리 조건화 교차 attention (default off → byte-동일)
            range_bias_enable=range_bias_enable,
            range_bias_log_space=range_bias_log_space,
            range_bias_init_lambda=range_bias_init_lambda,
            range_bias_init_sigma=range_bias_init_sigma,
            range_bias_per_head=range_bias_per_head,
            range_bias_eps=range_bias_eps)
        # [P56-B] model 쪽 거리 맵 생성 상태(off면 forward 에서 아무것도 안 만든다).
        self.p56b_range_bias = bool(range_bias_enable)
        self.p56b_source = list(range_bias_source)
        self._p56b_eps_present = 1e-6      # 모달 존재 판정(전부 0 = 결측) 임계
        self.fpn = SimpleFPN(dim, fpn_dim)
        self.head = FPNSegHead(fpn_dim, num_classes)
        # ── [P55] 무감독 다중블록 모달 게이트 ─────────────────────────────────
        # off(기본)면 이 블록이 모듈·hook·RNG 를 전혀 만들지 않아 baseline byte-동일.
        self.p55_gate = None
        self.p55_capture = None
        self.p55_var_w = float(p55_var_w)
        self.p55_var_floor = float(p55_var_floor)
        self._last_p55_r_scalar = None      # (B,M) 로깅 스냅샷
        self._last_p55_r_token = None       # (B,M,h,w) 로깅/분석 스냅샷(eval)
        self._last_p55_stats = None         # dict(mean/spatial_std/batch_std per modal)
        self._p55_r_token_live = None       # 학습 시 grad 살아 있는 r (loo BCE 용)
        if self.p55_enable:
            from .p55_gate import P55Gate, P55BlockCapture, frac_to_block
            n_blk = len(self.encoder.backbone.blocks)
            # frac → 1-indexed 블록(오름차순 유일). 캡처 hook 은 이 블록에만 건다.
            _blocks = sorted({frac_to_block(f, n_blk) for f in p55_fractions})
            if len(_blocks) != len(tuple(p55_fractions)):
                # 두 분수가 같은 블록으로 접히면 mixdepth n_fracs 규약이 깨진다 — 시끄럽게 막는다.
                raise ValueError(
                    f"[P55] FRACTIONS {tuple(p55_fractions)} 가 백본 {n_blk}블록에서 "
                    f"서로 다른 블록으로 매핑되지 않는다(→ {_blocks}). 분수 간격을 벌려라.")
            if cmlc_enable:
                raise ValueError(
                    "[P55] MODEL.CMLC.ENABLE 와 함께 쓸 수 없다 — CMLC 는 모달을 배치로 "
                    "합쳐 단일 forward 를 돌려 블록 hook 이 모달 순서로 발화하지 않는다.")
            self.p55_gate = P55Gate(
                dim=dim, num_modalities=self.num_modalities,
                fractions=tuple(p55_fractions), hidden=p55_hidden,
                r_floor=p55_r_floor, init_bias=p55_init_bias,
                use_agreement=p55_use_agreement)
            self.p55_capture = P55BlockCapture(self.encoder, _blocks)
            self._p55_blocks = _blocks
        # ── [P56-C] 센서 상태 조건부 LoRA 전문가 혼합(state_routed) ─────────────
        # off(기본, lora_mode != 'state_routed')면 이 블록이 모듈·hook·RNG 를 전혀
        # 만들지 않는다. 설계 = decisions/2026-09-30-p56-bc-modality-aware-design.md §2.
        self.p56c_router = None
        self._p56c_block = None
        self._p56c_apply_from = None
        self._p56c_block_frac = float(lora_router_block_frac)
        if lora_mode == 'state_routed':
            if cmlc_enable:
                raise ValueError(
                    "[P56-C] MODEL.LORA_MODE=state_routed 는 MODEL.CMLC.ENABLE 와 함께 "
                    "쓸 수 없다 — CMLC 는 모달을 배치로 합친 단일 forward 라 블록 hook "
                    "이 모달 순서로 발화하지 않아 α 를 모달별로 만들 수 없다.")
            from .p55_gate import frac_to_block
            from .p56c_router import StateRouter, attach_state_routed_alpha
            n_blk = len(self.encoder.backbone.blocks)
            _k = frac_to_block(float(lora_router_block_frac), n_blk)
            if not (1 <= _k < int(lora_router_apply_from_block)):
                # α 원천(블록 k 출력)이 나오기 전에 state_routed 블록이 돌면 상수 0.5
                # 로 조용히 섞인다 — 검증 가능한 설정만 허용한다(기본 k=6 < from=7).
                raise ValueError(
                    f"[P56-C] APPLY_FROM_BLOCK({lora_router_apply_from_block}) 는 라우터 "
                    f"블록(BLOCK_FRAC {lora_router_block_frac} → 블록 {_k})보다 커야 "
                    f"한다(≥ {_k + 1}). 기본: frac 0.25 → 블록 6, apply_from 7.")
            if not self.encoder.state_routed_layers:
                raise RuntimeError(
                    "[P56-C] encoder.state_routed_layers 가 비었다 — APPLY_FROM_BLOCK "
                    "이 백본 깊이를 넘었는지 확인하라.")
            self.p56c_router = StateRouter(
                dim=dim, num_modalities=self.num_modalities,
                hidden=int(lora_router_hidden), per_token=bool(lora_router_per_token))
            attach_state_routed_alpha(self.encoder, self.p56c_router, _k)
            self._p56c_block = _k
            self._p56c_apply_from = int(lora_router_apply_from_block)
        # [P36-Det] Router->detection seam. The seg path adds routed_logits to the
        # head logits, which the detection path (extract_det_pyramid) never sees, so
        # without this the router is dead weight for det. Project routed_logits
        # (num_classes ch) to fpn_dim + zero-init alpha residual on every pyramid
        # level => at init identical to router-off, comparable to P35-Det.
        if router_enable:
            self.det_router_proj = nn.Conv2d(num_classes, fpn_dim, 1)
            nn.init.zeros_(self.det_router_proj.weight)
            nn.init.zeros_(self.det_router_proj.bias)
            self.det_router_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.det_router_proj = None
            self.det_router_alpha = None

        # [P37b] ClassToken-lite-Learned auxiliary head (config-gated, default
        # OFF -> byte-identical to P36). Learned class tokens over the gated
        # fused stride-16 map; residual scale beta is zero-init (collapse-safe).
        self.classtoken = None
        if class_token_enable:
            self.classtoken = ClassTokenLiteHead(
                dim=dim, fpn_dim=fpn_dim, num_classes=num_classes,
                num_layers=class_token_layers, dim_t=class_token_dim,
                num_heads=class_token_heads, mlp_ratio=class_token_mlp_ratio,
                beta_init=class_token_beta_init)

        # [P37b-Det] ClassToken->detection seam (mirror of the P36 router seam). The
        # seg path adds token_logits to the head logits, which detection never sees.
        # Project token_logits (num_classes ch) to fpn_dim + zero-init alpha residual
        # on every pyramid level => at init identical to class-token-off (= P36-Det).
        if class_token_enable:
            self.det_classtoken_proj = nn.Conv2d(num_classes, fpn_dim, 1)
            nn.init.zeros_(self.det_classtoken_proj.weight)
            nn.init.zeros_(self.det_classtoken_proj.bias)
            self.det_classtoken_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.det_classtoken_proj = None
            self.det_classtoken_alpha = None

        # (중복 ClassTokenLiteHead 생성 블록 제거 — 감사 2026-07-21: 동일
        # 블록 2회 생성으로 init RNG 스트림이 어긋나 seed 재현 비교를 깨던
        # merge 잔재. 첫 생성(위)만 유지.)

        # [P38] Mask2Former-lite query head (config-gated, default OFF ->
        # byte-identical to P36). Learned queries + Hungarian mask-cls losses
        # give a panoptic-capable branch (MUSES PQ); its semantic scores are
        # merged collapse-safe via the ZERO-INIT beta residual.
        self.m2f = None
        self.m2f_loss_w = float(m2f_loss_w)
        if m2f_enable:
            self.m2f = MaskQueryLiteHead(
                dim=dim, fpn_dim=fpn_dim, num_classes=num_classes,
                num_queries=m2f_num_queries, num_layers=m2f_num_layers,
                dim_t=m2f_dim, num_heads=m2f_num_heads,
                mlp_ratio=m2f_mlp_ratio, beta_init=m2f_beta_init,
                w_cls=m2f_w_cls, w_bce=m2f_w_bce, w_dice=m2f_w_dice,
                no_obj_w=m2f_no_obj_w, num_points=m2f_points,
                deep_supervision=m2f_deep_supervision,
                use_modal_src=m2f_src_modal,
                num_modalities=self.num_modalities,
                anchored=m2f_anchored, point_quota=m2f_point_quota)

        # ── [P43] PanopticDual ──────────────────────────────────────────────
        # T-1 mask-classification head as an INDEPENDENT primary loss (no
        # residual, no gate, no blend into the pixel logits — 실패-키 1) and
        # T-2 PMT-style multi-depth lateral taps into the shared SimpleFPN.
        # Both default OFF -> the model is byte-identical to the P39.1 baseline.
        self.p43 = None
        self.p43_lambda = float(p43_lambda)
        self.p43_lambda_warmup_ep = int(p43_lambda_warmup_ep)
        self.p43_eval_head = bool(p43_eval_head)
        self.p43_sem_source = str(p43_sem_source).lower()
        if self.p43_sem_source not in ('pixel', 'query', 'sum'):
            raise ValueError(f"P43.SEM_SOURCE must be pixel|query|sum, "
                             f"got {p43_sem_source!r}")
        self.p43_thing_ids = list(p43_thing_ids) if p43_thing_ids else []
        if p43_m2f_head:
            self.p43 = MaskClsHead(
                fpn_dim=fpn_dim, num_classes=num_classes,
                num_queries=p43_num_queries, dec_layers=p43_dec_layers,
                dim_t=p43_dim, num_heads=p43_num_heads,
                mlp_ratio=p43_mlp_ratio, w_cls=p43_w_cls, w_bce=p43_w_bce,
                w_dice=p43_w_dice, no_obj_w=p43_no_obj_w,
                num_points=p43_num_points, oversample=p43_oversample,
                importance=p43_importance,
                deep_supervision=p43_deep_supervision)
        # lateral projections: one per tap, injected at the matching pyramid
        # level (shallow tap -> highest resolution). NOT zero-init and NOT
        # gated: they sit on the primary path and must earn gradient from step
        # one (실패-키 1 — "잔차로 살짝 얹기"는 반증 완료).
        #
        # [E1] P43 lateral 과 공용 경로. 탭 수집·투영·주입은 P43.LATERAL 과
        # MODEL.TAPS.ENABLE 어느 쪽이 켜져도 동일한 결선을 탄다.
        #   · taps_mode == 'mean'      : 모달 평균 후 슬롯당 단일 투영(self.p43_lateral)
        #                                — P43 기존 동작과 완전 동일(byte-identical).
        #   · taps_mode == 'per_modal' : 센서×슬롯 투영(self.taps_proj_permodal)을
        #                                각각 걸고 FPN 레벨에서 합산(모달별 탭 유지).
        # off(둘 다 꺼짐)면 아래 블록이 모듈도 RNG 도 건드리지 않아 baseline byte-동일.
        self.p43_lateral = None
        self.taps_proj_permodal = None
        self.p43_lateral_levels: List[int] = []
        n_taps = len(self.encoder.tap_layers)
        if (p43_lateral or self.taps_enable) and n_taps > 0:
            self.p43_lateral_levels = [min(i, 2) for i in range(n_taps)]
            # 모드: MODEL.TAPS 가 켜졌으면 그 MODE, 아니면 P43 는 항상 'mean'.
            _tmode = str(taps_mode).lower() if self.taps_enable else 'mean'
            if _tmode not in ('per_modal', 'mean'):
                raise ValueError(f"MODEL.TAPS.MODE 는 per_modal|mean 이어야 한다 "
                                 f"(got {taps_mode!r}).")
            if _tmode == 'per_modal' and cmlc_enable:
                # CMLC(forward_coupled)는 탭을 모달 평균으로만 돌려줘 per-modal
                # 탭을 얻을 수 없다 → 조용한 오동작 대신 거부(ISSUE-024류).
                raise ValueError("MODEL.TAPS.MODE: per_modal 은 MODEL.CMLC.ENABLE: "
                                 "true 와 함께 쓸 수 없다 (CMLC 가 탭을 모달 평균으로 "
                                 "합쳐 per-modal 탭이 사라진다). mean 을 쓰거나 CMLC 를 꺼라.")
            self.taps_mode = _tmode
            if _tmode == 'per_modal':
                # [E1 검수 수정 2026-09-07] per_modal 은 4탭을 SimpleFPN 4레벨(stride 4/8/16/32)에
                # 각각 배정한다 — 기존 min(i,2) 공식은 P43 mean 경로(byte-동일 유지)에만 둔다.
                self.p43_lateral_levels = [min(i, 3) for i in range(n_taps)]
            if _tmode == 'per_modal':
                # 센서마다 독립 투영(non-zero init = Conv2d 기본 kaiming). 각 센서의
                # 탭을 fpn_dim 으로 즉시 투영해 원본 dim 텐서를 들고 있지 않는다.
                self.taps_proj_permodal = nn.ModuleList(
                    nn.ModuleList(
                        nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, fpn_dim, 1))
                        for _ in range(n_taps))
                    for _ in range(self.num_modalities))
            else:
                self.p43_lateral = nn.ModuleList(
                    nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, fpn_dim, 1))
                    for _ in range(n_taps))
        self._p43_taps = None          # per-forward taps (mean=평균 raw / per_modal=투영·합산)
        self._last_p43_out = None      # eval-only, for panoptic_inference
        # [PQ] same stash for the P38/P39 M2F head. `_m2f_capture` is False
        # everywhere except inside _m2f_forward_out(), so the training and the
        # semantic eval paths are untouched (no extra tensor kept alive).
        self._last_m2f_out = None
        self._m2f_capture = False
        # eval-time ablation flags (tools/module_ablation attr_toggle 호환)
        self.p43_m2f_off = False
        self.p43_lateral_off = False

        # [P39] Dual-Path Compete (실패-키 문서 2026-07-20 반영, 전 항목 토글).
        # V1 trunk rank expansion: fused' = fused + Σ_m P_m(f_m). small-random
        # init (NOT zero — 키1: 소극 잔차 금지), 주 경로 소속이라 첫 스텝부터
        # CE gradient를 받는다. FUSED eff.rank 7/256 병목(키3) 직접 확장.
        self.trunk_exp = None
        self.trunk_gamma = None
        self.p39_trunk_mode = p39_trunk_mode
        # [A/B trunk] 트렁크 구현 선택. 'gated_mlp'(기본)에서는 아래 분기가
        # 한 번도 타지 않으므로 파라미터도 init RNG 소비도 늘지 않는다 =
        # 기존 전 모델과 byte-동일 (스모크 A가 이 성질을 검사한다).
        self.fusion_trunk = str(fusion_trunk).lower()
        if self.fusion_trunk not in ('gated_mlp', 'xattn', 'mean'):
            raise ValueError(f"MODEL.FUSION.TRUNK 는 gated_mlp|xattn|mean 이어야 "
                             f"한다 (got {fusion_trunk!r}).")
        self.trunk_xattn = None
        self.trunk_mean = None
        if self.fusion_trunk == 'mean':
            # [N2] MLE-SAM(2412.04220) 평균융합 팔 — 파라미터 0 트렁크가 게이트
            # 융합 출력을 per-modal 산술 평균으로 **교체**한다(MeanFusionTrunk).
            # gated_mlp/xattn 트렁크 파라미터를 만들지 않는다: mean 이 출력을
            # 통째로 대체하므로 만들면 DDP unused-parameter 사고만 낸다.
            # → 조용한 실패 금지: TRUNK_EXP: true 와 공존하면 "트렁크 확장을
            # 켠 mean"이라는 착각만 남으므로 거부한다.
            if p39_trunk_exp:
                raise ValueError("MODEL.FUSION.TRUNK: mean 은 MODEL.P39.TRUNK_EXP: "
                                 "false 와 함께 써야 한다 (mean 팔은 트렁크 "
                                 "파라미터를 만들지 않는다).")
            self.trunk_mean = MeanFusionTrunk()
        if self.fusion_trunk == 'xattn' and not p39_trunk_exp:
            # 조용한 실패 금지: 트렁크 자체가 없는데 TRUNK:xattn 을 준 config는
            # "xattn 을 켰다"고 착각한 채 baseline 을 돌린다.
            raise ValueError("MODEL.FUSION.TRUNK: xattn 은 MODEL.P39.TRUNK_EXP: true "
                             "를 요구한다 (트렁크가 없으면 교체할 대상이 없다).")
        if p39_trunk_exp:
            if self.fusion_trunk == 'xattn':
                # [A/B] gated-MLP 자리에 대칭 모달간 cross-attention 블록.
                # 합산은 gated_mlp 와 **같은** tanh(γ) 게이트 잔차(아래 γ 동일
                # init 0.1) — 두 팔의 차이를 per-modal 변환 하나로 국한한다.
                self.trunk_xattn = XAttnTrunk(
                    dim, self.num_modalities, num_layers=xattn_layers,
                    num_heads=xattn_heads, mlp_ratio=xattn_mlp_ratio,
                    ls_init=xattn_ls_init)
                self.trunk_gamma = nn.Parameter(
                    torch.full((self.num_modalities,), float(xattn_gamma_init)))
            elif p39_trunk_mode == 'gated_mlp':
                # [P39.1-R1] 선형 1×1의 암묵적 저rank 편향(deep matrix
                # factorization/DirectCLR — P39에서 lidar rank 4.7 붕괴의 유력
                # 원인)을 제거: LN→1×1→GELU→1×1 비선형 + tanh(γ) 게이트(ReZero/
                # LLaMA-Adapter 계열이나 γ init은 0이 아니라 0.1 — 아래
                # 참조) — shortcut이 초기 gradient
                # highway가 되어 LoRA를 저rank 코드로 조각하는 것을 막는다.
                # V1의 night +2.50 기여 메커니즘은 보존.
                h = int(p39_trunk_hidden)
                self.trunk_exp = nn.ModuleList(
                    nn.Sequential(LayerNorm2d(dim),
                                  nn.Conv2d(dim, h, 1), nn.GELU(),
                                  nn.Conv2d(h, dim, 1))
                    for _ in range(self.num_modalities))
                # γ init 0.1 (NOT 0): tanh(0)=0이면 MLP가 gradient를 전혀 못
                # 받아 키1(수동 zero-결선 사장, 4연속)의 재판이 된다. 0.1이면
                # 게이트는 사실상 닫혀 있으면서(≈0.0997) 첫 스텝부터 흐른다.
                self.trunk_gamma = nn.Parameter(
                    torch.full((self.num_modalities,), 0.1))
            else:
                self.trunk_exp = nn.ModuleList(
                    nn.Conv2d(dim, dim, 1) for _ in range(self.num_modalities))
                for m in self.trunk_exp:
                    nn.init.normal_(m.weight, std=0.01)
                    nn.init.zeros_(m.bias)
        # [P39.1-R2] VICReg variance+covariance 정규화 (per-modal 토큰,
        # lidar 가중 강화) — 붕괴 "복원"용. per-GPU 서브샘플, fp32, sync 불요.
        self.p391_vicreg = p391_vicreg
        self.p391_vicreg_lvar = float(p391_vicreg_lvar)
        self.p391_vicreg_lcov = float(p391_vicreg_lcov)
        self.p391_vicreg_tokens = int(p391_vicreg_tokens)
        _lidx = self.modalities.index('lidar') if 'lidar' in self.modalities else -1
        self.p391_vicreg_w = [
            p391_vicreg_lidar_w if i == _lidx else p391_vicreg_other_w
            for i in range(self.num_modalities)]
        # [P41] FCR — fused between-class 분산비 η² 최대화(supervised aux, Phase-0 deficit 교정)
        self.p41_fcr = bool(p41_fcr)
        self.p41_fcr_lambda = float(p41_fcr_lambda)
        # [P42-M1] 조건부 균형 img 마스킹 — fusion이 lidar/event를 쓰도록 강제(train only)
        self.p42_mask_img = bool(p42_mask_img)
        self.p42_mask_frac = float(p42_mask_frac)
        self.p42_mask_warmup_ep = int(p42_mask_warmup_ep)
        self._img_idx = self.modalities.index('img') if 'img' in self.modalities else -1
        self._lidar_idx = self.modalities.index('lidar') if 'lidar' in self.modalities else -1
        self._p42_img_idx = self._img_idx          # P42 시절 이름 (호환 유지)
        self._last_p42_mask = None   # (B,) 진단용(마스킹된 샘플)
        # [P44-B3] 커버리지 패턴 국소 마스킹 — P42 전역 img-drop의 승격.
        # P42와 **직교**: p42_mask_img 경로는 손대지 않았고, MODE 'global'이
        # P42와 같은 의미를 P44 config로 재현한다(ablation 연속성).
        self.p44_local_mask = bool(p44_local_mask)
        self.p44_mask_mode = str(p44_mask_mode)
        self.p44_mask_frac = float(p44_mask_frac)
        self.p44_mask_warmup_ep = int(p44_mask_warmup_ep)
        self.p44_area_ratio = tuple(p44_area_ratio)
        self.p44_num_regions = tuple(int(v) for v in p44_num_regions)
        self.p44_coverage_dilate = int(p44_coverage_dilate)
        self.p44_blob_grid = int(p44_blob_grid)
        self.p44_blob_p = float(p44_blob_p)
        self._last_p44_mask = None   # (B,1,H,W) 마스킹된 영역 (1 = img 제거)
        # [P44-M3] hard-pixel aux: 마스킹 영역에서 fused가 틀린 픽셀에 생존 모달 aux 집중
        self.p44_hard_pixel_aux = bool(p44_hard_pixel_aux)
        self.p44_hard_pixel_w = float(p44_hard_pixel_w)
        # [P44-V1] presence 재정규화 (학습 파라미터 0, 추론 경로에도 적용)
        self.p44_validity_renorm = bool(p44_validity_renorm)
        self.p44_validity_dilate = int(p44_validity_dilate)
        # ── [P46-C3] Domain-Invariant Class-Prototype Consistency ────────────
        # per-class EMA prototype bank + prototype-contrastive CE (학습 전용).
        # feature source = 픽셀 head의 stride-4 m_feat (fpn_dim) — 최종 분류를
        # 실제로 담당하는 표현이라 여기서 클래스 표현을 도메인불변으로 묶는 것이
        # test 전이에 직접 작용한다. 손실은 detach된 prototype을 타깃으로 삼아
        # gradient가 전부 feature 경로로 흐른다(키1, zero-init 잔차 아님).
        self.p46_proto_lambda = float(p46_proto_lambda)
        self.p46_proto_warmup_ep = int(p46_proto_warmup_ep)
        self.p46_proto_agree_lambda = float(p46_proto_agree_lambda)
        self.p46_proto_src = str(p46_proto_dim_src).lower()
        if self.p46_proto_src not in ('mfeat', 'fused', 'permodal'):
            raise ValueError(f"P46.C3_PROTO.FEATURE must be mfeat|fused|permodal, "
                             f"got {p46_proto_dim_src!r}")
        # [E3] permodal = 센서별 독립 bank. off/mfeat/fused 경로는 이 필드가 None이라
        # 모듈·버퍼·RNG 를 전혀 건드리지 않는다(기존 config state_dict byte-불변).
        self.p46_proto = None
        self.p46_proto_permodal = None
        if p46_proto:
            if self.p46_proto_src == 'permodal':
                # 센서별 bank M개 — 각 bank의 특징원은 per-modal 백본 출력 feats[i]
                # (채널 = 백본 dim=1024, m_feat/fused와 무관). PrototypeBank 그대로
                # 재사용해 같은 prototype-contrastive CE를 센서마다 독립으로 건다.
                self.p46_proto_permodal = nn.ModuleList([
                    P46.PrototypeBank(
                        num_classes=num_classes, dim=dim, momentum=p46_proto_ema,
                        temperature=p46_proto_temp, pixels=p46_proto_pixels)
                    for _ in range(self.num_modalities)])
            else:
                _pdim = fpn_dim if self.p46_proto_src == 'mfeat' else dim
                self.p46_proto = P46.PrototypeBank(
                    num_classes=num_classes, dim=_pdim, momentum=p46_proto_ema,
                    temperature=p46_proto_temp, pixels=p46_proto_pixels)
        # [E3] 로깅용 진단 스냅샷(학습 영향 0). 트레이너가 매 로그 주기에 읽는다.
        self._last_permodal_proto = None     # dict{modal_name: float}
        self._last_proto_agree = 0.0
        # ── [E4] 혼동 쌍 margin 손실 (confusion-pair margin) ─────────────────
        # 카드 = decisions/2026-09-07-daily-cycle-experiment-cards.md §1 "E4".
        # C-3(클래스별 "당김") 위에 얹는 혼동 쌍별 "밀어냄": DELIVER 붕괴가 특정
        # 쌍(RailTrack→Sky/Static, Wall→Building 등)으로 흡수되므로, GT=c 픽셀에서
        # 정답(c)과 혼동(j)의 prototype/로짓 마진을 hinge로 벌린다. 쌍은 학습 시작
        # 시(auto: warmup 후 검증셋 혼동행렬 top-k, 명시: 클래스 이름/인덱스 리스트)
        # 한 번 고정한다 — 확정·broadcast는 train_reliadino.py가 결선한다.
        # 🔴 ENABLE=false면 버퍼조차 만들지 않는다 → state_dict byte-동일(off 계약).
        self.p46_cm_enable = bool(p46_cm_enable)
        self.p46_cm_source = str(p46_cm_source).lower()
        self.p46_cm_margin = float(p46_cm_margin)
        self.p46_cm_lambda = float(p46_cm_lambda)
        self.p46_cm_val_images = int(p46_cm_val_images)
        self.p46_cm_warmup_ep = int(p46_cm_warmup_ep)
        self._cm_auto_k = None          # auto_val_k<k>이면 k(int), 명시 리스트면 None
        self._cm_pair_names = None      # 명시 리스트면 [[a,b],...](이름/인덱스) — 트레이너 해석
        self._last_cm_loss = 0.0        # 로깅 스냅샷(직전 스텝 손실)
        self._last_cm_pairs = None      # 로깅 스냅샷(arm된 (c,j) 리스트)
        if self.p46_cm_enable:
            if self.p46_cm_source not in ('proto', 'logit'):
                raise ValueError(f"[E4] CONFUSION_MARGIN.SOURCE must be proto|logit, "
                                 f"got {p46_cm_source!r}")
            if self.p46_cm_source == 'proto' and not p46_proto:
                # SOURCE=proto의 margin 앵커는 C-3 prototype bank다 — 그게 없으면
                # 조용히 no-op이 되므로 시끄럽게 막는다.
                raise ValueError(
                    "[E4] CONFUSION_MARGIN.SOURCE=proto는 P46.C3_PROTO.ENABLE=true가 "
                    "필요하다(prototype bank가 margin 앵커다). SOURCE: logit을 쓰거나 "
                    "C3_PROTO를 켜라.")
            spec = p46_cm_pairs
            if isinstance(spec, str):
                s = spec.strip().lower()
                if not s.startswith('auto_val_k'):
                    raise ValueError(f"[E4] PAIRS 문자열은 'auto_val_k<k>' 형식이어야 "
                                     f"한다, got {spec!r}")
                self._cm_auto_k = int(s[len('auto_val_k'):])
                if self._cm_auto_k < 1:
                    raise ValueError(f"[E4] auto_val_k<k>의 k는 ≥1이어야 한다, "
                                     f"got {spec!r}")
                n_pairs = self._cm_auto_k
            elif isinstance(spec, (list, tuple)) and len(spec) > 0:
                self._cm_pair_names = [list(p) for p in spec]
                n_pairs = len(self._cm_pair_names)
            else:
                raise ValueError(f"[E4] PAIRS는 'auto_val_k<k>' 또는 비지 않은 "
                                 f"리스트여야 한다, got {spec!r}")
            # 쌍 버퍼(고정 크기, -1=미확정 행) + armed 플래그. persistent=True:
            # resume 시 재계산 없이 이어쓰도록 체크포인트에 남긴다.
            self.register_buffer('_cm_pairs',
                                 torch.full((n_pairs, 2), -1, dtype=torch.long))
            self.register_buffer('_cm_armed', torch.zeros((), dtype=torch.long))
        # [P46-C2/C3] 보조 branch(마스킹/스타일 2-view) forward가 주 forward와
        # **정확히 같은 파라미터 집합**을 쓰도록 P39 path-dropout 추첨을 재생한다.
        # 이유(DDP): find_unused_parameters=True는 마지막 forward의 그래프로
        # unused 집합을 정하는데, 두 forward의 경로가 갈리면 한쪽에서만 쓰인
        # 파라미터가 "unused로 ready 처리된 뒤 hook이 또 발화" → reducer 사망.
        self._p46_replay_path = False
        self._p46_last_path_r = None
        # [P45-F1] feature-space fog style 일관성 (기본 off)
        self.p45_fogstyle = bool(p45_fogstyle)
        self.p45_prob = float(p45_prob)
        self.p45_sigma = float(p45_sigma)
        self.p45_weight = float(p45_weight)
        self.p45_detach_clean = bool(p45_detach_clean)
        # V5 compete-and-arbitrate: per-class Λ (softplus(0)=0.69, 죽은 시작
        # 아님) + 학습 시 path dropout 경쟁(dense-only/query-only/combined) +
        # router 직접 CE 감독(의존→기여 전환, 키2). β 잔차(반증 완료)는 arbiter
        # 활성 시 사용하지 않는다.
        self.arb_lambda = nn.Parameter(torch.zeros(num_classes)) if p39_arbiter else None
        self.p39_path_dropout_p = float(p39_path_dropout_p)
        self.p39_router_ce_w = float(p39_router_ce_w)
        # eval-time ablation flags (tools/module_ablation attr_toggle 호환)
        self.p39_query_off = False
        # [2026-08-05] p39_query_off의 반대쪽 측정용: dense(FPN head) 기여를 빼고
        # **query 단독**으로 semantic을 얼마나 하는지 읽는다. 학습의 query-only
        # turn(아래 path dropout)을 추론에 토글로 노출한 것.
        # 🔴 추론 전용 — self.training일 때는 절대 참조하지 않는다.
        self.p39_dense_off = False
        # [HIRES] 추론 전용: on=학습과 동일, off=어댑터 출력을 FPN pyramid에 더하지 않음,
        # recombine=dense 로짓은 off pyramid, 질의 헤드의 m_feat·pyramid_out은 on pyramid.
        self.hires_infer_mode = 'on'
        self.p39_trunkexp_off = False

        # [P40] RCA — Reliability-Conditioned Attenuation (학습 전용).
        # 5세대 반증된 "추론-시 신뢰도 재가중" 대신 같은 신호를 "학습-시
        # 조건화"로 사용: 모델 자신의 rel 추정이 카메라 열화를 가리키는
        # 샘플(배치 하위 분위)의 img FEATURE를 soft 감쇠(hard-zero 금지,
        # 2403.04245의 missing-지름길 역효과 회피) + lidar readout 보조 CE로
        # gradient 출구 제공. 최근접 선행 OPM(T-PAMI'24)/SGMA와의 차별 4축은
        # decisions/2026-07-21 문서 참조.
        self.rca_enable = rca_enable
        self.rca_p_max = float(rca_p_max)
        self.rca_warmup_ep = int(rca_warmup_ep)
        self.rca_quantile = float(rca_quantile)
        self.rca_alpha_min = float(rca_alpha_min)
        self.rca_alpha_max = float(rca_alpha_max)
        self.rca_readout_w = float(rca_readout_w)
        self.rca_img_idx = self.modalities.index('img') if 'img' in self.modalities else -1
        self.rca_lidar_idx = self.modalities.index('lidar') if 'lidar' in self.modalities else -1
        self._rca_pick = None            # (B,) bool, 학습 스텝별
        self._last_lidar_validity = None  # (B,) [P40-C1] 리턴 유효 픽셀 비율
        # [P40-F1] rel(img) 분위 임계값은 "현재 미니배치"가 아니라 최근 관측
        # 분포에서 뽑는다. per-GPU 배치 quantile은 BATCH_SIZE=1(MUSES)에서
        # 1원소의 분위수 = 그 값 자신이 되어 `r_img <= thr`가 **항상 참**이 되고,
        # RCA가 확률 p_t짜리 **무조건** modality dropout으로 퇴화한다 —
        # P33에서 no-op으로 판정났고 2403.04245가 역효과를 실증한 그 설계다.
        # BATCH_SIZE=2에서도 하위 30%가 아니라 하위 50%가 뽑힌다.
        #
        # 🔴 DDP 의미론 주의: 이 버퍼들은 register_buffer라서 DDP의
        # broadcast_buffers=True(기본값)가 **매 forward마다 rank0의 값을 전 rank에
        # 덮어쓴다.** persistent=False는 state_dict에만 영향을 줄 뿐
        # named_buffers()에는 그대로 나오므로 broadcast 대상이다. 따라서 실효
        # 동작은 "rank0이 본 최근 buf_size개"의 분위수를 전 rank가 공유하는 것이고,
        # 윈도는 buf_size×world가 아니라 buf_size다. rank0 스트림도 iid 표본이라
        # 수치적으로는 무해하며, 오히려 rank 간 임계값이 정확히 일치해 유리하다.
        # 진짜 rank-로컬을 원하면 DDP(..., broadcast_buffers=False) 또는
        # _ddp_params_and_buffers_to_ignore 등록이 필요하다.
        # ⚠️ M2F를 끈 DDP config에서는 이 버퍼가 buffer-broadcast collective를
        # 새로 켜게 된다(M2F on이면 empty_weight 버퍼로 이미 켜져 있어 증분 0).
        # train_reliadino.py의 07-12 NCCL desync 이력과 관련 — 그 조합을 새로
        # 만들 때 주의.
        self.rca_buf_size = int(rca_buf_size)
        self.rca_min_fill = int(rca_min_fill)
        if self.rca_buf_size < 1:
            raise ValueError(f"RCA.BUF_SIZE must be >= 1, got {self.rca_buf_size}")
        if self.rca_min_fill > self.rca_buf_size:
            # 이 조합이면 _rca_threshold가 영원히 None -> RCA가 무음 no-op이 된다.
            # 조용히 죽는 대신 시끄럽게 보정한다(ISSUE-024류 무음 실패 방지).
            print(f"[P40][warn] RCA.MIN_FILL({self.rca_min_fill}) > "
                  f"BUF_SIZE({self.rca_buf_size}) — RCA가 영구 비활성화되므로 "
                  f"MIN_FILL을 {self.rca_buf_size}로 낮춘다.")
            self.rca_min_fill = self.rca_buf_size
        self.register_buffer('_rca_buf', torch.zeros(self.rca_buf_size),
                             persistent=False)
        self.register_buffer('_rca_buf_n', torch.zeros((), dtype=torch.long),
                             persistent=False)
        self.register_buffer('_rca_buf_ptr', torch.zeros((), dtype=torch.long),
                             persistent=False)
        # 진단(pick_rate)은 train_reliadino.py가 self._rca_pick으로 이미 집계하므로
        # 여기서 별도 필드를 만들지 않는다 — 중복인 데다 micro-step마다
        # GPU->CPU 동기화를 추가하게 된다.

        # M2 seam (asymmetric modality dropout) — default OFF: it helped nothing
        # at mid-run so far (P33 empirical constraint 4); seam kept for P34.2.
        self.modal_dropout = modal_dropout
        self.modal_dropout_p = modal_dropout_p
        self.modal_dropout_targets = tuple(int(t) for t in modal_dropout_targets)
        self.modal_dropout_warmup_ep = int(modal_dropout_warmup_ep)
        self._current_epoch = 0          # trainer sets this each epoch
        self._last_dropped_modality = None
        # [analysis] SAM2 표준 훅 미러링 (seg_analysis 도구 무수정 동작; 학습 영향 0)
        self._last_per_modal_feats = None
        self._last_per_modal_outputs = None
        self._last_uamm_spatial = None
        # [analysis §0.5] 피쳐 특성화 tap (eval-only, plain attr, detach → 학습 영향 0)
        self._last_fused_postfusion = None   # T3: fusion 직후 fused (fused-level 모듈 이전)
        self._last_fused_prehead = None      # T5: _decode 직전 fused (CEFR·trunk_exp 등 fused-level
                                             #     모듈 이후. router/classtoken/m2f는 이 뒤 logit-level이라 미포함)
        self._ret_fused_prehead = False      # [QAF-ST] 학습 시 교사 특징 정합용

        # ── [P47-2] Uni-modal Balance (구 D-2) ───────────────────────────────
        # 모달별 **독립** 경량 head + uni-modal CE (학습 전용, 추론 경로 불변).
        # 진단 = modality laziness: 융합 손실만으로 학습하면 지배 모달(RGB)의
        # uni-modal feature가 under-optimize 된다 (2305.01233 / 1905.12681 /
        # 2203.12221). 손실은 주 손실에 직접 합산된다(키1 — zero-init 잔차 아님).
        # 🔴 **가장 마지막에 생성**한다: off일 때 이 블록이 init RNG 스트림을
        #    전혀 건드리지 않아야 P39.1 baseline과 seed 재현이 일치한다(2026-07-21
        #    ClassTokenLiteHead 중복 생성으로 스트림이 어긋났던 사고의 교훈).
        self.p47_2 = None
        if p47_2_unibal:
            self.p47_2 = P47.UniModalBalance(
                dim=dim, num_classes=num_classes,
                num_modalities=self.num_modalities,
                active=P47.resolve_modals(p47_2_modals, self.modalities),
                head=p47_2_head, hidden=p47_2_hidden, lambda_u=p47_2_lambda_u,
                warmup_ep=p47_2_warmup_ep, gt_div=p47_2_gt_div,
                reduce=p47_2_reduce)

        # ── [P51] CMLC — 인코딩-시간 cross-modal LoRA coupling ────────────────
        # 선택한 ViT block 경계에서 per-modal 저랭크 코드를 결합(cmlc.py) — 결합
        # 이 block 중간에 일어나 이후 block 이 결합된 표현으로 계속 인코딩한다.
        # default OFF: 이 블록이 init RNG 스트림을 전혀 건드리지 않아야 기존
        # 계보와 seed 재현이 일치한다(P47-2 주석의 사고 교훈 — 가장 마지막에
        # 생성). [F] dominant-mask forcing 은 별도 단계로 이번엔 없다.
        self.cmlc_enable = bool(cmlc_enable)
        self.cmlc_layers = [int(i) for i in cmlc_layers]
        self.cmlc = None
        if self.cmlc_enable:
            self.cmlc = CrossModalLoRACoupling(
                num_modalities=self.num_modalities, dim=dim,
                r=int(cmlc_rank), num_couple_points=len(self.cmlc_layers))

        # ── [P52] adaptive 컨트롤러 (C3/UniBal, 전부 default OFF) ─────────────
        # 온라인 병리 지표가 P46-C3 λ / P47-2 λ_u를 연속 조절한다(단일-config
        # 자기-적응 — decisions/2026-08-31-p52-rxdino-adaptive-amendment.md).
        # 컨트롤러는 파라미터 0·buffer persistent=False → off든 on이든
        # state_dict 키가 늘지 않는다. **가장 마지막에 생성**(P47-2/CMLC와 같은
        # 규약 — off 경로의 init RNG 스트림 불변).
        self.c3_adaptive = None
        self.unibal_adaptive = None
        if c3_adaptive:
            if self.p46_proto is None:
                raise ValueError(
                    "[P52] C3_ADAPTIVE는 P46.C3_PROTO.ENABLE 이 필요하다 — "
                    "λ_c 를 적용할 prototype 손실이 없으면 무음 no-op이 된다"
                    "(ISSUE-024류).")
            self.c3_adaptive = P52.C3Adaptive(
                num_classes=num_classes, lambda_max=c3_adaptive_lambda_max,
                tau=c3_adaptive_tau, momentum=c3_adaptive_momentum,
                warmup_ep=c3_adaptive_warmup_ep)
        if unibal_adaptive:
            # P47_2.ENABLE 과 독립 토글: 헤드가 없으면 **여기서 만든다**(재사용
            # 우선). head/hidden/modals/gt_div/reduce는 P47_2 config을 그대로
            # 따른다 — λ_u 만 컨트롤러가 지배한다.
            if self.p47_2 is None:
                self.p47_2 = P47.UniModalBalance(
                    dim=dim, num_classes=num_classes,
                    num_modalities=self.num_modalities,
                    active=P47.resolve_modals(p47_2_modals, self.modalities),
                    head=p47_2_head, hidden=p47_2_hidden,
                    lambda_u=p47_2_lambda_u, warmup_ep=0,
                    gt_div=p47_2_gt_div, reduce=p47_2_reduce)
            # λ_u 의 warmup 게이트(forward epoch < warmup_ep → None 반환)는
            # 컨트롤러가 소유한다(균일 소값 0.05). P47_2.WARMUP_EP 이 남아 있으면
            # 두 warmup이 겹쳐 epoch 해석이 갈라지므로 여기서 0으로 통일한다.
            self.p47_2.warmup_ep = 0
            self.unibal_adaptive = P52.UniBalAdaptive(
                num_modalities=self.num_modalities,
                active=self.p47_2.active,
                lambda_u_max=unibal_adaptive_lambda_u_max,
                cap=unibal_adaptive_cap, momentum=unibal_adaptive_momentum,
                warmup_ep=unibal_adaptive_warmup_ep,
                warmup_small=unibal_adaptive_warmup_small)

        # ── [DETAIL_BRANCH] 고해상도 세부 가지 (default OFF) ──────────────────
        # 입력 이미지에 가벼운 conv 스템을 걸어 stride-4/8 세부를 뽑아 FPN pyramid
        # 의 대응 레벨에 게이트 잔차로 더한다(detail_branch.py). TAPS(stride-16 토큰
        # 4탭)와 **독립**이라 동시 사용 가능. off면 self.detail=None → 이 블록이
        # 모듈·RNG·버퍼를 전혀 건드리지 않아 baseline byte-동일. **가장 마지막에
        # 생성**(P47-2/CMLC/P52 규약 — off 경로 init RNG 스트림 불변).
        self.detail = None
        self._detail_feats = None       # per-forward 세부 특징(레벨 리스트, fpn_dim)
        if detail_enable:
            if str(detail_input_norm).lower() != 'same':
                # 'same' = 백본에 넣는 것과 동일한 전처리 입력을 그대로 쓴다(현재
                # 유일 지원). 다른 값을 조용히 무시하면 "정규화를 켰다"는 착각을 남긴다.
                raise ValueError(
                    f"[DETAIL] INPUT_NORM 은 현재 'same' 만 지원한다 "
                    f"(got {detail_input_norm!r}).")
            # 입력 채널: 이 파이프라인은 모달을 공유 백본(단일 patch_embed, 3ch)에
            # 넣으므로 전 모달 3채널이다(encoder.forward 계약 'x: (B,3,H,W)').
            # 로더가 다른 채널을 준다면 shared_stem 은 첫 conv 만 모달별로 폴백한다.
            self.detail = DetailStem(
                in_ch=3, fpn_dim=fpn_dim, stem_dim=detail_stem_dim,
                levels=detail_levels, mode=detail_mode,
                num_modalities=self.num_modalities, norm=detail_norm,
                gate_init=detail_gate_init)

        # ── [BOUNDARY_REFINE/R1] depth 에지-prior FPN 정제 (default OFF) ───────
        # depth 모달의 불연속(에지)을 경계 prior 로 삼아 SimpleFPN stride-4(/8)
        # 특징을 정제한다(depth 를 특징으로 융합하지 않는다 — 반증된 축). off면
        # self.boundary_refine=None → _apply_boundary_refine 가 no-op(byte-동일).
        # **가장 마지막에 생성**(P47-2/CMLC/P52/DETAIL 규약 — off 경로 init RNG 불변).
        self._depth_idx = (self.modalities.index('depth')
                           if 'depth' in self.modalities else -1)
        self.boundary_refine = None
        self._brefine_depth = None       # per-forward depth 텐서 캐시(에지원)
        if brefine_enable:
            if self._depth_idx < 0:
                # 조용한 no-op 금지: depth 모달이 없으면 에지 prior 를 만들 수 없다.
                raise ValueError(
                    "[BREFINE] MODEL.BOUNDARY_REFINE.ENABLE=true 는 DATASET.MODALS 에 "
                    "'depth' 가 있어야 한다 (depth 에지를 경계 prior 로 쓴다).")
            self.boundary_refine = BoundaryRefine(
                fpn_dim=fpn_dim, levels=brefine_levels,
                k_init=brefine_k_init, gamma_init=brefine_gamma_init)

        # ── [HIRES_ADAPTER] 고해상 경로 (default OFF) ─────────────────────────
        # DINOv3_Adapter 식 SpatialPrior + extractor 전용 InteractionBlock 으로 ViT
        # 의미를 끌어온 고해상 conv 특징을 FPN pyramid 에 **게이트 없이** 더한다
        # (hires_adapter.py). 탭 4개(블록 6/12/18/24)를 key/value 로 쓰므로 TAPS 가
        # 켜져 4탭을 수집해야 한다. off면 self.hires=None → _apply_hires_adapter 가
        # no-op(byte-동일). **가장 마지막에 생성**(DETAIL/BREFINE 뒤 규약 — off 경로
        # init RNG 스트림 불변).
        self.hires = None
        self._hires_feats = None        # per-forward 어댑터 출력(레벨 리스트, fpn_dim)
        self._hires_taps = None         # per-forward 센서합산·DIM투영 탭(4개)
        if hires_enable:
            if self.cmlc_enable:
                # CMLC(forward_coupled)는 탭을 모달 평균으로만 돌려줘 센서별 탭 투영을
                # 할 수 없다 → 조용한 오동작 대신 거부.
                raise ValueError("[HIRES] MODEL.HIRES_ADAPTER.ENABLE 은 MODEL.CMLC.ENABLE "
                                 "과 함께 쓸 수 없다 (CMLC 가 탭을 모달 평균으로 합쳐 "
                                 "센서별 탭이 사라진다).")
            n_taps = len(self.encoder.tap_layers)
            if not self.taps_enable or n_taps != 4:
                # 조용한 무시 금지: 어댑터는 탭 4개(블록 6/12/18/24)가 필요하다.
                raise ValueError(
                    "[HIRES] MODEL.HIRES_ADAPTER.ENABLE=true 는 MODEL.TAPS.ENABLE=true "
                    "와 LAYERS 4개(예: [6,12,18,24])를 요구한다 "
                    f"(taps_enable={self.taps_enable}, n_taps={n_taps}).")
            self.hires = HiResAdapter(
                fpn_dim=fpn_dim, num_taps=n_taps, num_modalities=self.num_modalities,
                tap_in_dim=dim, dim=hires_dim, stem_dim=hires_stem_dim,
                mode=hires_mode, n_heads=hires_n_heads, n_points=hires_n_points,
                deform_ratio=hires_deform_ratio, cffn_ratio=hires_cffn_ratio,
                extra_extractors=hires_extra_extractors,
                modal_names=self.modalities, modals=hires_modals,
                sensor_select=hires_sensor_select)

        # ── [SGA] 구조 안내 어댑터 (default OFF) ───────────────────────────────
        # 탭 블록 4개(MODEL.TAPS.LAYERS)에서 센서 특징 지도에 병목 변형 합성곱 잔차를
        # 더한다. "어디를 볼지(오프셋·변조)"는 고해상 stem 의 구조 특징에서 예측하고
        # 모든 센서가 같은 안내를 쓴다(sga.py). off면 self.encoder.sga=None →
        # 인코더 경로가 baseline 과 byte-동일. **가장 마지막에 생성**(HIRES 뒤 규약 —
        # off 경로 init RNG 스트림 불변).
        self._sga_on = False
        self._sga_placement = 'inblock'
        self._sga_uses_stem = False
        self._sga_stem_prior = None       # per-forward stem levels(hires 재사용)
        self._sga_rel_sup_w = float(sga_rel_sup_w)
        self._sga_restore_w = float(sga_restore_w)
        self._sga_rel_target_mode = str(sga_rel_target).lower()
        self._sga_rel_tau = float(sga_rel_tau)
        self._sga_needs_clean = bool(sga_enable and (self._sga_restore_w > 0 or self._sga_rel_target_mode in ('featdist', 'hybrid')))
        self._sga_labels = None
        self._sga_clean = None
        self._sga_aux = {}
        if sga_enable:
            _guide = str(sga_guide).lower()
            _pass = str(sga_pass).lower()
            _place = str(sga_placement).lower()
            _offset_head = str(sga_offset_head).lower()
            _guide_weights = bool(sga_guide_weights)
            _guide_contrast = bool(sga_guide_contrast)
            _exchange = str(sga_exchange).lower()
            _res_gate = str(sga_res_gate).lower()
            _rel_head = str(sga_rel_head).lower()
            if _exchange not in ('none', 'guided', 'reliability'):
                raise ValueError(f"[SGA] MODEL.SGA.EXCHANGE 는 none|guided|reliability 이어야 한다 "
                                 f"(got {sga_exchange!r}).")
            if _res_gate not in ('none', 'sensor_softmax', 'reliability'):
                raise ValueError(f"[SGA] MODEL.SGA.RES_GATE 는 none|sensor_softmax|reliability 이어야 한다 "
                                 f"(got {sga_res_gate!r}).")
            if _rel_head not in ('none', 'private'):
                raise ValueError('[SGA] MODEL.SGA.REL_HEAD 는 none|private 이어야 한다.')
            if self._sga_rel_target_mode not in ('label', 'featdist', 'hybrid'):
                raise ValueError('[SGA] MODEL.SGA.REL_TARGET 는 label|featdist|hybrid 이어야 한다.')
            if self._sga_rel_tau <= 0 or self._sga_rel_sup_w < 0 or self._sga_restore_w < 0:
                raise ValueError('[SGA] REL_TAU 는 양수, REL_SUP_W·RESTORE_W 는 음수가 아니어야 한다.')
            if (_exchange == 'reliability' or _res_gate == 'reliability'
                    or self._sga_rel_sup_w > 0 or self._sga_restore_w > 0) and _rel_head == 'none':
                raise ValueError('[SGA] 신뢰도 교환·게이트·손실은 REL_HEAD=private 를 요구한다.')
            if self._sga_restore_w > 0 and _exchange == 'none':
                raise ValueError('[SGA] RESTORE_W>0 은 EXCHANGE 를 요구한다.')
            if self._sga_rel_target_mode == 'hybrid' and (self.p42_mask_img or self.p44_local_mask):
                # hybrid 는 손상 입력과 깨끗한 입력의 차이로 "입력이 바뀐 비율"을 잰다. 모델 안의 img 마스킹
                # (P42 · P44)은 손상 입력에만 걸려 그 비율에 섞인다. 조용히 틀리지 않게 조합을 막는다.
                raise ValueError('[SGA] REL_TARGET=hybrid 는 모델 안의 img 마스킹(P42_MASK_IMG · P44_LOCAL_MASK)과 '
                                 '함께 쓸 수 없다(마스킹이 입력 변화 비율에 섞인다).')
            if str(sga_rel_input).lower() == 'raw' and self._sga_rel_sup_w <= 0:
                # 원본 통계 가지(Rraw)는 신뢰도 손실로만 학습된다. 손실이 없으면 gradient 를 받지 못한다.
                raise ValueError('[SGA] REL_INPUT=raw 는 REL_SUP_W>0 을 요구한다.')
            if self._sga_rel_target_mode in ('featdist', 'hybrid') and (_exchange == 'none' or self._sga_rel_sup_w <= 0):
                raise ValueError('[SGA] REL_TARGET=featdist|hybrid 는 EXCHANGE 와 REL_SUP_W>0 을 요구한다.')
            if _guide not in ('side', 'self', 'side_private'):
                raise ValueError(f"[SGA] GUIDE 는 side|self|side_private 이어야 한다 "
                                 f"(got {sga_guide!r}).")
            if _pass not in ('offsets', 'values'):
                raise ValueError(f"[SGA] PASS 는 offsets|values 이어야 한다 (got {sga_pass!r}).")
            if _place not in ('inblock', 'taps'):
                raise ValueError(f"[SGA] PLACEMENT 는 inblock|taps 이어야 한다 "
                                 f"(got {sga_placement!r}).")
            if _pass == 'values' and _guide != 'side':
                raise ValueError("[SGA] PASS: values 는 GUIDE: side 만 허용한다.")
            if _offset_head not in ('shared', 'per_sensor'):
                raise ValueError("[SGA] MODEL.SGA.OFFSET_HEAD 는 shared|per_sensor 이어야 "
                                 f"한다 (got {sga_offset_head!r}).")
            if (_offset_head == 'per_sensor' or _guide_weights or _guide_contrast) and \
                    (_guide != 'side' or _pass != 'offsets'):
                raise ValueError("[SGA] MODEL.SGA.OFFSET_HEAD=per_sensor 또는 "
                                 "MODEL.SGA.GUIDE_WEIGHTS=true 또는 "
                                 "MODEL.SGA.GUIDE_CONTRAST=true 는 GUIDE: side 와 "
                                 "PASS: offsets 만 허용한다.")
            n_taps = len(self.encoder.tap_layers)
            if n_taps != 4:
                raise ValueError(
                    "[SGA] MODEL.SGA.ENABLE=true 는 탭 4개(MODEL.TAPS.ENABLE=true 와 "
                    f"LAYERS 4개, 예: [6,12,18,24])를 요구한다 (n_taps={n_taps}).")
            if self.cmlc_enable:
                raise ValueError(
                    "[SGA] MODEL.SGA.ENABLE 은 MODEL.CMLC.ENABLE(forward_coupled 경로)과 "
                    "함께 쓸 수 없다 — CMLC 는 모달을 배치로 합쳐 블록 hook 이 센서 "
                    "순서로 발화하지 않아 센서별 안내를 만들 수 없다.")
            # stem 을 쓰는 모드(side, side_private, values)는 HIRES_ADAPTER 가 켜져 있어야
            # 한다(stem = hires.spm). self + offsets 만 stem 없이 돈다.
            _needs_hires = not (_guide == 'self' and _pass == 'offsets')
            if _needs_hires and self.hires is None:
                raise ValueError(
                    "[SGA] GUIDE=side|side_private 또는 PASS=values 는 "
                    "MODEL.HIRES_ADAPTER.ENABLE=true 를 요구한다(stem = hires.spm). "
                    "GUIDE=self, PASS=offsets 만 stem 없이 쓸 수 있다.")
            _modal_idx = (self.hires.modal_indices if self.hires is not None
                          else tuple(range(self.num_modalities)))
            _hdim = self.hires.dim if self.hires is not None else 0
            # [SGA-APPLY] MODEL.SGA.APPLY_MODALS 센서 이름 → 인덱스(오름차순 튜플).
            # None/키 없음 → 전 센서. 모르는 이름·빈 리스트·중복은 막는다. 구조 특징 S
            # 는 여전히 전 센서 stem 에서 만들고, 바뀌는 것은 잔차를 더하는 센서뿐이다.
            if sga_apply_modals is None:
                _apply_idx = None
            else:
                _names = list(sga_apply_modals)
                if len(_names) == 0:
                    raise ValueError(
                        "[SGA] APPLY_MODALS 가 빈 리스트다 — 최소 한 센서는 걸어야 "
                        "한다(전 센서면 키를 빼라).")
                _seen, _idxs = set(), []
                for _nm in _names:
                    if _nm not in self.modalities:
                        raise ValueError(
                            f"[SGA] APPLY_MODALS 의 '{_nm}' 가 DATASET.MODALS"
                            f"({self.modalities})에 없다.")
                    _i = self.modalities.index(_nm)
                    if _i in _seen:
                        raise ValueError(f"[SGA] APPLY_MODALS 에 '{_nm}' 가 중복된다.")
                    _seen.add(_i)
                    _idxs.append(_i)
                _apply_idx = tuple(sorted(_idxs))
            if (_exchange != 'none' or _res_gate != 'none' or _rel_head != 'none') and (
                    _offset_head != 'per_sensor' or _guide != 'side' or _pass != 'offsets'
                    or len(_apply_idx if _apply_idx is not None
                           else range(self.num_modalities)) < 2):
                raise ValueError("[SGA] MODEL.SGA.EXCHANGE/RES_GATE 는 "
                                 "OFFSET_HEAD=per_sensor, GUIDE=side, PASS=offsets, "
                                 "APPLY_MODALS 2개 이상만 허용한다.")
            sga = StructureGuidedAdapter(
                num_modalities=self.num_modalities, embed_dim=dim,
                bottleneck_dim=int(sga_dim), struct_dim=int(sga_struct_dim),
                guide=_guide, pass_mode=_pass, hires_dim=_hdim,
                modal_indices=_modal_idx, apply_indices=_apply_idx,
                offset_head=_offset_head, guide_weights=_guide_weights,
                guide_contrast=_guide_contrast, exchange=_exchange,
                res_gate=_res_gate, rel_head=_rel_head, rel_detach=sga_rel_detach,
                rel_self_bias=sga_rel_self_bias, rel_sharp=sga_rel_sharp,
                rel_input=sga_rel_input)
            sga.restore = self._sga_restore_w > 0
            self.encoder.set_sga(sga, _place)
            self._sga_on = True
            self._sga_placement = _place
            self._sga_uses_stem = (_guide != 'self')

        # ── [DRN-261222-02] 희소 센서 토큰 주입기 (default OFF) ────────────────
        # None(키 없음·ENABLE false)이면 이 블록이 모듈·RNG 를 전혀 건드리지 않아
        # forward·state_dict 가 baseline 과 byte-동일. **가장 마지막에 생성**(SGA 뒤
        # 규약 — off 경로 init RNG 스트림 불변).
        self._sparse_inject_on = False
        if sparse_inject is not None:
            from .sparse_inject import SparseSensorInjector
            _si_modals = list(sparse_inject.get('MODALS', []))
            _si_idx = []
            for _nm in _si_modals:
                if _nm not in self.modalities:
                    raise ValueError(
                        f"[SPARSE-INJECT] MODALS 의 '{_nm}' 가 DATASET.MODALS"
                        f"({self.modalities})에 없다.")
                _si_idx.append(self.modalities.index(_nm))
            _si_blocks = list(sparse_inject.get('BLOCKS', [6, 12, 18]))
            _tap = list(self.encoder.tap_layers)   # 0-indexed 블록 인덱스(오름차순)
            if not _tap:
                raise ValueError(
                    "[SPARSE-INJECT] 탭이 없는 모델이다 — MODEL.TAPS.ENABLE=true 와 "
                    "주입 블록을 포함한 LAYERS 가 필요하다.")
            _si_slots = []
            for _b in _si_blocks:
                _zero = int(_b) - 1            # 1-indexed → 0-indexed
                if _zero not in _tap:
                    raise ValueError(
                        f"[SPARSE-INJECT] BLOCKS 의 블록 {_b} 가 탭 목록에 없다 "
                        f"(탭 1-indexed = {[i + 1 for i in _tap]}). 탭 블록 중에서 고를 것.")
                _si_slots.append(_tap.index(_zero))
            _si_slots = sorted(set(_si_slots))
            _si_hidden = int(sparse_inject.get('HIDDEN', 32))
            _si_enc_dim = int(sparse_inject.get('ENC_DIM', 256))
            _si_module = SparseSensorInjector(
                embed_dim=dim, modal_indices=_si_idx, slots=_si_slots,
                hidden=_si_hidden, enc_dim=_si_enc_dim)
            self.encoder.set_sparse_inject(_si_module, _si_slots)
            self._sparse_inject_on = True
            _rank0_si = (not torch.distributed.is_initialized()
                         or torch.distributed.get_rank() == 0)
            if _rank0_si:
                print(f"[SPARSE-INJECT] modals={_si_modals} blocks={_si_blocks} "
                      f"slots={_si_slots} hidden={_si_hidden} enc_dim={_si_enc_dim} "
                      f"params={_si_module.num_params():,}", flush=True)

        # [E-LORA] 학습가능 파라미터 수 보고(plan.md "파라미터 수 보고"). LoRA 항은
        # qkv 래퍼 안의 어댑터 텐서(.base 제외)만 센다. rank0 에서 한 줄만 출력한다.
        _rank0 = (not torch.distributed.is_initialized()
                  or torch.distributed.get_rank() == 0)
        if _rank0 and self.detail is not None:
            _dp = sum(p.numel() for p in self.detail.parameters())
            print(f"[DETAIL] mode={detail_mode} levels={list(detail_levels)} "
                  f"params={_dp:,} gate_init={detail_gate_init}", flush=True)
        if _rank0 and self.boundary_refine is not None:
            _bp = sum(p.numel() for p in self.boundary_refine.parameters())
            print(f"[BREFINE] levels={self.boundary_refine.strides} "
                  f"gate={self.boundary_refine.gate_values()} "
                  f"k={float(self.boundary_refine.k):.2f} "
                  f"tau={float(self.boundary_refine.tau):.2f} params={_bp:,}",
                  flush=True)
        if _rank0 and self.hires is not None:
            if hires_modals is not None:
                print(f"[HIRES] MODALS={list(hires_modals)} "
                      f"(indices {list(self.hires.modal_indices)})", flush=True)
            _hp = sum(p.numel() for p in self.hires.parameters())
            print(f"[HIRES] dim={hires_dim} mode={hires_mode} "
                  f"n_heads={hires_n_heads} n_points={hires_n_points} "
                  f"extra_extractors={hires_extra_extractors} "
                  f"sensor_select={self.hires.sensor_select} params={_hp:,}", flush=True)
        if _rank0 and self._sga_on:
            _sga = self.encoder.sga
            _sp = sum(p.numel() for p in _sga.parameters())
            _apply_names = ','.join(self.modalities[i] for i in _sga.apply_indices)
            _head_suffix = (f" offset_head={_sga.offset_head} "
                            f"guide_weights={_sga.guide_weights} "
                            f"guide_contrast={_sga.guide_contrast}"
                            if (_sga.offset_head != 'shared' or _sga.guide_weights
                                or _sga.guide_contrast) else '')
            _xg_suffix = (f" exchange={_sga.exchange} res_gate={_sga.res_gate}"
                          if (_sga.exchange != 'none' or _sga.res_gate != 'none') else '')
            _rel_suffix = (f" rel_head={_sga.rel_head} rel_target={self._sga_rel_target_mode} "
                           f"rel_sup_w={self._sga_rel_sup_w} rel_detach={_sga.rel_detach} "
                           f"restore_w={self._sga_restore_w} rel_input={_sga.rel_input}"
                           if _sga.rel_head != 'none' else '')
            print(f"[SGA] guide={_sga.guide} pass={_sga.pass_mode} "
                  f"placement={self._sga_placement} dim={_sga.dim} "
                  f"struct_dim={_sga.struct_dim} params={_sp:,}"
                  f" apply={_apply_names}{_head_suffix}{_xg_suffix}{_rel_suffix}", flush=True)
        if _rank0:
            n_lora = sum(p.numel() for n, p in self.named_parameters()
                         if p.requires_grad and '.attn.qkv.' in n and '.base.' not in n)
            n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"[E-LORA] mode={self.encoder.lora_mode} "
                  f"lora_trainable={n_lora:,} total_trainable={n_train:,}")
        if _rank0 and self.p56c_router is not None:
            # [P56-C] 학습 기동 로그 — [E-LORA] 바로 옆에 한 줄(라우터 구성 요약).
            _rp = sum(p.numel() for p in self.p56c_router.parameters())
            print(f"[P56-C] router params={_rp:,} "
                  f"apply_from_block={self._p56c_apply_from} "
                  f"block_frac={self._p56c_block_frac}", flush=True)
        if _rank0 and getattr(self.fusion, 'qaf_enable', False):
            _qp = (sum(p.numel() for p in self.fusion.quality_head.parameters())
                   if self.fusion.quality_head is not None else 0)
            _sp = (sum(p.numel() for p in self.fusion.qaf_self_layer.parameters())
                   if self.fusion.qaf_self_layer is not None else 0)
            _mn = [self.modalities[i] for i in self.fusion.qaf_mask_idx]
            print(f"[QAF] modals={_mn} self_attn={self.fusion.qaf_self_attn_on} "
                  f"key_mask={self.fusion.qaf_key_mask} "
                  f"wmean={self.fusion.qaf_weighted_mean} "
                  f"head_params={_qp:,} self_attn_params={_sp:,}", flush=True)
        if _rank0 and self.p55_gate is not None:
            _gp = sum(p.numel() for p in self.p55_gate.parameters())
            print(f"[P55] blocks(1-idx)={self._p55_blocks} "
                  f"fractions={self.p55_gate.fractions} "
                  f"mask_modals={[self.modalities[i] for i in self.fusion.qaf_mask_idx]} "
                  f"key_mask={self.fusion.qaf_key_mask} wmean={self.fusion.qaf_weighted_mean} "
                  f"self_attn={self.fusion.qaf_self_attn_on} r_floor={self.p55_gate.r_floor} "
                  f"gate_params={_gp:,} var_w={self.p55_var_w}", flush=True)

        # [DRN-261228-02] SPARSE_SPLAT — 희소 센서 지도를 "창 안에서 가까운 점 우선"으로
        # 모으는 학습 층. __init__ 의 가장 마지막에 생성해, off·LEARN false 일 때 다른
        # 모듈의 초기화 RNG 스트림을 건드리지 않는다(off=모듈 미생성 byte-동일,
        # LEARN false=state_dict 에 키 없음·RNG 미사용).
        self.sparse_splat = None
        self.sparse_splat_apply = 'both'
        if sparse_splat is not None:
            from .sparse_splat import SparseSplat
            _ss_modals = list(sparse_splat.get('MODALS', []))
            if not _ss_modals:
                raise ValueError("[SPARSE-SPLAT] MODALS 가 비어 있다.")
            _ss_idx = []
            for _nm in _ss_modals:
                if _nm == 'img' or _nm not in self.modalities:
                    raise ValueError(
                        f"[SPARSE-SPLAT] MODALS 의 '{_nm}' 는 DATASET.MODALS"
                        f"({self.modalities}) 의 비-img 센서여야 한다.")
                _ss_idx.append(self.modalities.index(_nm))
            _ss_apply = str(sparse_splat.get('APPLY', 'both'))
            if _ss_apply not in ('both', 'vit', 'hires'):
                raise ValueError(
                    f"[SPARSE-SPLAT] APPLY={_ss_apply!r} 는 both·vit·hires 중 하나여야 한다.")
            if _ss_apply == 'hires' and self.hires is None:
                raise ValueError(
                    "[SPARSE-SPLAT] APPLY=hires 인데 고해상 경로(HIRES_ADAPTER)가 꺼져 있다.")
            # [DRN-261230-01] KERNEL·KEY_CH·BETA_INIT 은 스칼라 또는 {센서 이름: 값}
            # dict. dict 의 이름은 SPARSE_SPLAT.MODALS 안의 센서여야 하며, 인덱스로
            # 바꿔 SparseSplat 에 넘긴다. 스칼라면 지금처럼 그대로(cast 후) 넘긴다.
            def _ss_map(_key, _default, _cast, _allow_none):
                _raw = sparse_splat.get(_key, _default)
                if isinstance(_raw, dict):
                    _m = {}
                    for _nm, _v in _raw.items():
                        if _nm not in _ss_modals:
                            raise ValueError(
                                f"[SPARSE-SPLAT] {_key} 의 '{_nm}' 는 SPARSE_SPLAT.MODALS"
                                f"({_ss_modals}) 에 없다.")
                        _ix = self.modalities.index(_nm)
                        if _v is None:
                            if not _allow_none:
                                raise ValueError(
                                    f"[SPARSE-SPLAT] {_key} 의 '{_nm}' 값은 null 일 수 없다.")
                            _m[_ix] = None
                        else:
                            _m[_ix] = _cast(_v)
                    return _m
                if _raw is None:
                    if _allow_none:
                        return None
                    raise ValueError(f"[SPARSE-SPLAT] {_key} 값은 null 일 수 없다.")
                return _cast(_raw)

            _ss_kernel = _ss_map('KERNEL', 5, int, False)
            _ss_key_ch = _ss_map('KEY_CH', 0, int, True)
            _ss_beta = _ss_map('BETA_INIT', 300.0, float, False)
            _ss_learn = bool(sparse_splat.get('LEARN', True))
            self.sparse_splat = SparseSplat(
                modal_indices=_ss_idx, kernel=_ss_kernel, key_ch=_ss_key_ch,
                beta_init=_ss_beta, learn=_ss_learn)
            self.sparse_splat_apply = _ss_apply
            _rank0_ss = (not torch.distributed.is_initialized()
                         or torch.distributed.get_rank() == 0)
            if _rank0_ss:
                def _ss_disp(_v):
                    if isinstance(_v, dict):
                        return {self.modalities[_ix]: _vv for _ix, _vv in _v.items()}
                    return _v
                print(f"[SPARSE-SPLAT] modals={_ss_modals} kernel={_ss_disp(_ss_kernel)} "
                      f"key_ch={_ss_disp(_ss_key_ch)} beta_init={_ss_disp(_ss_beta)} "
                      f"learn={_ss_learn} apply={_ss_apply} "
                      f"params={self.sparse_splat.num_params():,}",
                      flush=True)

        # [DRN-261229-01] DEPTH_TOKENS — 지정한 센서의 탭(얕은 블록) 토큰을 그 센서의 마지막
        # 토큰에 저랭크 잔차로 더해 융합 입력을 만든다. SPARSE_SPLAT 뒤, __init__ 의 가장
        # 마지막에 생성한다(off 면 미생성 · RNG 미사용 → byte-동일).
        self.depth_tokens = None
        if depth_tokens is not None:
            from .depth_tokens import DepthTokenMixer
            _dt_modals = list(depth_tokens.get('MODALS', []))
            if not _dt_modals:
                raise ValueError("[DEPTH-TOKENS] MODALS 가 비어 있다.")
            _dt_idx = []
            for _nm in _dt_modals:
                if _nm not in self.modalities:
                    raise ValueError(
                        f"[DEPTH-TOKENS] MODALS 의 '{_nm}' 가 DATASET.MODALS"
                        f"({self.modalities})에 없다.")
                _dt_idx.append(self.modalities.index(_nm))
            _dt_tap = list(self.encoder.tap_layers)    # 0-indexed 블록
            if not _dt_tap:
                raise ValueError("[DEPTH-TOKENS] 탭이 없는 모델이다 — MODEL.TAPS.ENABLE=true 가 필요하다.")
            if self.cmlc_enable:
                raise ValueError("[DEPTH-TOKENS] CMLC 와 함께 쓸 수 없다(센서별 탭이 없다).")
            _dt_blocks = [int(_b) for _b in depth_tokens.get('BLOCKS', [6, 12])]
            _dt_slots = []
            for _b in _dt_blocks:                      # 중복 허용(대조 팔 [24, 24])
                if _b - 1 not in _dt_tap:
                    raise ValueError(
                        f"[DEPTH-TOKENS] BLOCKS 의 블록 {_b} 가 탭 목록에 없다 "
                        f"(탭 1-indexed = {[i + 1 for i in _dt_tap]}).")
                _dt_slots.append(_dt_tap.index(_b - 1))
            _dt_rank = int(depth_tokens.get('RANK', 128))
            self.depth_tokens = DepthTokenMixer(
                embed_dim=dim, modal_indices=_dt_idx, slots=_dt_slots, rank=_dt_rank)
            if (not torch.distributed.is_initialized()
                    or torch.distributed.get_rank() == 0):
                print(f"[DEPTH-TOKENS] modals={_dt_modals} blocks={_dt_blocks} "
                      f"slots={_dt_slots} rank={_dt_rank} "
                      f"params={self.depth_tokens.num_params():,}", flush=True)

    # ── M2: P33._maybe_drop_modality port (zero-input replacement, train only) ─
    def _maybe_drop_modality(self, batched_input):
        if not (self.modal_dropout and self.training):
            return batched_input
        m = len(batched_input)
        if m < 2:
            return batched_input
        p = self.modal_dropout_p
        if self.modal_dropout_warmup_ep > 0:
            p = p * min(1.0, float(self._current_epoch) / self.modal_dropout_warmup_ep)
        if float(torch.rand(1).item()) >= p:
            return batched_input
        targets = [t for t in self.modal_dropout_targets if 0 <= t < m]
        if not targets:
            return batched_input
        j = targets[int(torch.randint(len(targets), (1,)).item())]
        self._last_dropped_modality = j
        new_input = list(batched_input)
        new_input[j] = torch.zeros_like(new_input[j])
        return new_input

    def _p42_mask_img(self, batched_input):
        """[P42-M1] 조건부 균형 img 마스킹 (train only). 배치의 일부 샘플에서 img 입력을 0으로 →
        fusion이 그 샘플을 lidar/event로 풀도록 강제 = 지배 모달 의존 완화(MCRM 2603.17705식).
        RCA(P40, 추론-시 감쇠·유해)와 다름: **학습 시에만**, 추론은 항상 full-modality.
        무조건 dropout(P33 실패)과 다름: **균형 분할**(일부만·full 샘플 유지) + 커리큘럼 ramp."""
        self._last_p42_mask = None
        if not (self.p42_mask_img and self.training and self._p42_img_idx >= 0):
            return batched_input
        B = batched_input[0].shape[0]
        frac = self.p42_mask_frac
        if self.p42_mask_warmup_ep > 0:
            frac = frac * min(1.0, float(self._current_epoch) / self.p42_mask_warmup_ep)
        if frac <= 0:
            return batched_input
        # [발견 A] 확률적 per-sample 마스킹 — round(B·frac) 양자화(B=2에서 계단함수·BS1 무음) 회피,
        # ramp가 실제 연속(각 샘플 prob=frac). rank별 독립이나 기대비율은 frac 유지.
        mask = (torch.rand(B, device=batched_input[0].device) < frac).float()
        if float(mask.sum()) < 1.0:
            return batched_input           # 이 배치는 우연히 아무것도 안 뽑힘
        self._last_p42_mask = mask
        new_input = list(batched_input)
        img = new_input[self._p42_img_idx]
        keep = (1.0 - mask).view(-1, *([1] * (img.dim() - 1)))
        new_input[self._p42_img_idx] = img * keep   # 마스킹된 샘플의 img → 0
        return new_input

    def _p44_local_mask(self, batched_input):
        """[P44-B3] 커버리지 패턴 **국소** img 마스킹 (train only, 추론은 항상 full).

        P42(M-1)는 뽑힌 샘플의 img를 통째로 0으로 만들었다 — "img가 아예 없는"
        분포는 추론에 존재하지 않으므로 학습↔추론 정합이 나쁘다. B-3는 img를
        **영역 단위로** 지우고 그 영역의 다른 모달은 그대로 두어, 실제로 일어나는
        상황("이 영역의 카메라 정보가 열화/부재, lidar는 살아 있음")을 연습시킨다.
        MODE 'coverage'는 그 영역을 **같은 샘플의 lidar 리턴 패턴**에서 뽑는다
        (§7-b: partial coverage는 예외가 아니라 기본 상태).
        """
        self._last_p44_mask = None
        if not (self.p44_local_mask and self.training and self._img_idx >= 0):
            return batched_input
        frac = self.p44_mask_frac * P44.ramp(self._current_epoch,
                                             self.p44_mask_warmup_ep)
        if frac <= 0:
            return batched_input
        lidar = batched_input[self._lidar_idx] if self._lidar_idx >= 0 else None
        region = P44.sample_region_mask(
            batched_input[self._img_idx], frac, mode=self.p44_mask_mode,
            lidar=lidar, area_ratio=self.p44_area_ratio,
            num_regions=self.p44_num_regions,
            coverage_dilate=self.p44_coverage_dilate,
            blob_grid=self.p44_blob_grid, blob_p=self.p44_blob_p)
        if region is None:
            return batched_input               # 이 배치는 아무 샘플도 안 뽑힘
        self._last_p44_mask = region
        new_input = list(batched_input)
        new_input[self._img_idx] = new_input[self._img_idx] * (1.0 - region)
        return new_input

    def set_grad_checkpointing(self, enable: bool = True):
        self.encoder.set_grad_checkpointing(enable)

    # ── [P43] lateral taps + loss schedule ──────────────────────────────────
    def _encode_all(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        """Per-modality encoding; also collects the [P43-T2] lateral taps.

        The taps are averaged over modalities with FIXED uniform weights — a
        deterministic reduction, not a learned/inferred modality weighting
        (which is the reverse-engineered failure path C-2). The projections
        that follow are trainable, the backbone stays frozen.

        [P51] CMLC on → 모달을 (M,B,C,H,W)로 쌓어 encoder.forward_coupled(배치-
        모달 단일 forward + block 경계 결합)로 갈아끼운다. forward_coupled 가
        last_taps 를 모달 평균으로 채워 주므로 여기서는 그대로 소비한다.
        cmlc_enable 이 False 면 아래 순차 루프가 **그대로** 돈다(기존 경로
        100% 불변 가드).
        """
        # [E1] mean(P43) 이든 per_modal 이든 어느 투영이라도 있으면 탭을 수집한다.
        # [HIRES] 어댑터가 켜져 있으면 TAPS 가 꺼져 있어도 탭을 수집해야 한다(탭을
        # key/value 로 쓴다). p43_lateral_off 은 P43 lateral 전용 ablation 이므로
        # 어댑터 수집에는 영향을 주지 않는다.
        self._hires_taps = None
        self._sga_stem_prior = None
        collect = (((self.p43_lateral is not None
                     or self.taps_proj_permodal is not None)
                    and not self.p43_lateral_off)
                   or self.hires is not None
                   # [SGA] taps 배치는 last_taps 사본에 적용하므로 수집이 필요하다
                   # (inblock 은 hook 이 블록 출력을 직접 고쳐 수집과 무관).
                   or (self._sga_on and self._sga_placement == 'taps')
                   or self.depth_tokens is not None)          # [DEPTH-TOKENS] 탭을 읽는다
        self.encoder.collect_taps = collect     # don't pay for taps we discard
        _permodal = (self.taps_mode == 'per_modal'
                     and self.taps_proj_permodal is not None)
        # [SGA] stem 안내 준비(순차 forward 경로 전용 — CMLC 와는 init 에서 배타).
        # stem 을 쓰는 모드(side, side_private, values)는 센서 루프 **전에** stem 을 한 번
        # 돌려 levels(hires 재사용)와 센서별 레벨 투영(안내용)을 얻는다. self 모드는 stem
        # 없이 돌아 guidance 의 pj 가 None 이다. set_sga_guidance 가 hook 에 심는다.
        if self._sga_on:
            if self._sga_uses_stem:
                levels, per_level_pj = self.hires.spm.forward_with_per_sensor(x)
                self._sga_stem_prior = levels
                guidance = {'pj': per_level_pj, 'cache': {}}
                if self.encoder.sga.rel_input == 'raw':
                    guidance.update(raw=x, patch=self.encoder.patch)
                self.encoder.set_sga_guidance(guidance)
            else:
                guidance = {'pj': None, 'cache': {}}
                if self.encoder.sga.rel_input == 'raw':
                    guidance.update(raw=x, patch=self.encoder.patch)
                self.encoder.set_sga_guidance(guidance)
        if self.cmlc_enable and self.cmlc is not None:
            # CMLC 는 per_modal 과 공존 불가(init 에서 거부) → 여기선 mean 만 온다.
            stack = torch.stack(list(x), dim=0)          # (M, B, C, H, W)
            feats = self.encoder.forward_coupled(
                stack, self.cmlc, self.cmlc_layers)
            self._p43_taps = (list(self.encoder.last_taps)
                              if (collect and self.encoder.last_taps) else None)
            return feats
        sga = self.encoder.sga
        # [SGA 값 교환] 센서 루프 전에 어댑터를 건너뛴 no-grad 사전 패스로 각 센서의 탭 특징을
        # 얻어 안내에 싣는다(받는 센서가 다른 센서의 값을 섞어 모을 때 읽는다). 교환을 끈
        # 분석 토글(_xchg_off)에서는 읽히지 않으므로 사전 패스도 돌지 않는다.
        if (self._sga_on and sga is not None and sga.exchange != 'none'
                and not sga._xchg_off and self.encoder._sga_guidance is not None):
            enc = self.encoder
            saved_skip, saved_collect = enc._sga_skip_point, enc.collect_taps
            with torch.no_grad():
                enc._sga_skip_point = frozenset(range(len(enc.tap_layers)))
                enc.collect_taps = True
                try:
                    src = []
                    for i in range(self.num_modalities):
                        if sga.applies_to(i):
                            enc(x[i], i)
                            src.append([t.detach() for t in enc.last_taps])
                        else:
                            src.append(None)
                finally:
                    enc._sga_skip_point, enc.collect_taps = saved_skip, saved_collect
            enc._sga_guidance['src'] = src
        # 신뢰도 목표와 복원 기준은 현재 forward 의 열화 라벨이 있을 때만 계산한다.
        if (self._sga_on and sga is not None and sga.rel_head != 'none'
                and self.training and self._sga_labels is not None):
            if getattr(self, '_last_dropped_modality', None) is not None:
                # 모델이 스스로 지운 센서(MODEL.MODAL_DROPOUT)는 Degrader 라벨에 없다. 그대로 두면
                # 지워진 센서의 신뢰도 목표가 1 로 잘못 만들어진다. 조용히 틀리지 않게 막는다.
                raise ValueError('[SGA] REL_HEAD 는 MODEL.MODAL_DROPOUT 과 함께 쓸 수 없다'
                                 '(모델이 지운 센서는 손상 라벨에 없다). TRAIN.QAF 의 열화만 쓴다.')
            guidance = self.encoder._sga_guidance
            hw = (x[0].shape[-2] // self.encoder.patch,
                  x[0].shape[-1] // self.encoder.patch)
            if self._sga_needs_clean and self._sga_clean is not None:
                enc = self.encoder
                saved_skip, saved_collect = enc._sga_skip_point, enc.collect_taps
                clean = [None] * self.num_modalities
                with torch.no_grad():
                    enc._sga_skip_point = frozenset(range(len(enc.tap_layers)))
                    enc.collect_taps = True
                    try:
                        for i in sga.apply_indices:
                            damaged = ((self._sga_labels['presence'][:, i] < 0.5)
                                       | (self._sga_labels['op'][:, i] != 0)).any()
                            if damaged:
                                enc(self._sga_clean[i], i)
                                clean[i] = [t.detach() for t in enc.last_taps]
                    finally:
                        enc._sga_skip_point, enc.collect_taps = saved_skip, saved_collect
                guidance['clean'] = clean
            if self._sga_rel_target_mode in ('featdist', 'hybrid'):
                if 'src' not in guidance or 'clean' not in guidance:
                    raise ValueError('[SGA] featdist/hybrid 목표는 손상·깨끗한 사전 패스를 요구한다.')
                if self._sga_rel_target_mode == 'hybrid':
                    target = _sga_rel_target_hybrid(guidance['src'], guidance['clean'],
                                                    sga.apply_indices, self._sga_rel_tau,
                                                    self._sga_labels, hw, x,
                                                    self._sga_clean, self.encoder.patch)
                else:
                    target = _sga_rel_target_featdist(guidance['src'], guidance['clean'],
                                                       sga.apply_indices, self._sga_rel_tau,
                                                       self._sga_labels)
            else:
                target = _sga_rel_target(self._sga_labels, sga.apply_indices, hw)
            guidance['rel_target'] = target
            sga.reliability(guidance, target.shape[-2:])
        feats, acc = [], None
        for i in range(self.num_modalities):
            feats.append(self.encoder(x[i], i))
            if self.depth_tokens is not None:
                # [DEPTH-TOKENS] last_taps 가 다음 센서에서 덮이기 전에 읽는다. 탭 자체는 안 바꾼다.
                feats[-1] = self.depth_tokens(feats[-1], self.encoder.last_taps, i)
            # encoder.last_taps is overwritten on every call -> accumulate now
            # (summing in place avoids materializing a stacked (M,B,C,h,w)).
            if collect and self.encoder.last_taps:
                lt = self.encoder.last_taps
                if self.hires is not None and i in self.hires.modal_indices:
                    # [HIRES] 센서 raw 탭을 즉시 DIM 투영한다(raw 1024ch 를 센서 수만큼
                    # 들고 있지 않기 위해 — 다음 센서 forward 에서 last_taps 가 덮인다).
                    # 기존 taps_proj_permodal 과 별개 파라미터라 아래 P43/TAPS 누적과
                    # 간섭하지 않는다. [SENSOR_SELECT] tap/both 에서는 슬롯별 합산 대신
                    # 센서별로 보관한다(슬롯 4개 × 센서 n개, 센서 순서=modal_indices).
                    hpj = self.hires.project_sensor_taps(i, lt)
                    if self.hires.tap_select:
                        if self._hires_taps is None:
                            self._hires_taps = [[t] for t in hpj]
                        else:
                            for slot, t in zip(self._hires_taps, hpj):
                                slot.append(t)
                    else:
                        self._hires_taps = (hpj if self._hires_taps is None
                                            else [a + b for a, b in zip(self._hires_taps, hpj)])
                if _permodal:
                    # [E1] 센서별 투영을 즉시 걸어 fpn_dim 으로 낮추고(원본 dim 미보유)
                    # 슬롯별로 모달 합산 → 융합은 이 합산이 담당(트렁크는 최종 feats
                    # 를 별도로 융합). raw 탭은 다음 모달 forward 에서 덮여 사라진다.
                    proj_i = self.taps_proj_permodal[i]
                    pj = [proj_i[j](lt[j]) for j in range(len(lt))]
                    acc = pj if acc is None else [a + b for a, b in zip(acc, pj)]
                else:
                    acc = list(lt) if acc is None else [a + b for a, b in zip(acc, lt)]
        if acc is None:
            self._p43_taps = None
        elif _permodal:
            self._p43_taps = acc                      # 투영·합산 완료(fpn_dim)
        else:
            self._p43_taps = [t / float(self.num_modalities) for t in acc]
        if self._sga_on:
            guidance = self.encoder._sga_guidance
            self._sga_aux = {}
            if (sga._rel_train is not None and guidance.get('rel_target') is not None
                    and self._sga_rel_sup_w > 0):
                self._sga_aux['sga_rel'] = self._sga_rel_sup_w * F.binary_cross_entropy_with_logits(
                    sga._rel_train.float(), guidance['rel_target'].float())
            terms = guidance['cache'].get('restore')
            if terms:
                self._sga_aux['sga_restore'] = self._sga_restore_w * torch.stack(terms).mean()
            sga._rel_train = None
            # [SGA] 안내는 센서 루프 동안만 유효 — 루프 뒤 해제(stem prior 는 hires 호출용
            # 으로 forward 까지 유지). 순차 forward 오염 방지.
            self.encoder.set_sga_guidance(None)
        return feats

    def _p43_lambda_now(self) -> float:
        """lambda(t): 0.1 -> 1.0 over LAMBDA_WARMUP_EP epochs, scaled by LAMBDA."""
        w = self.p43_lambda_warmup_ep
        if w <= 0:
            return self.p43_lambda
        r = min(1.0, max(0.0, float(self._current_epoch) / float(w)))
        return self.p43_lambda * (0.1 + 0.9 * r)

    def _apply_p43_lateral(self, pyramid: List[torch.Tensor]) -> List[torch.Tensor]:
        """[P43-T2/E1] inject the frozen-ViT multi-depth taps into the SimpleFPN.

        per_modal: `self._p43_taps` 는 이미 fpn_dim 으로 투영·모달합산돼 있으니
        레벨로 보간해 더하기만 한다. mean: raw 평균 탭을 슬롯 투영 후 더한다.
        얕은 탭 → 고해상 레벨(p43_lateral_levels)은 두 모드 공통."""
        taps = self._p43_taps
        if self.p43_lateral_off or not taps:
            return pyramid
        if self.taps_mode == 'per_modal':
            out = list(pyramid)
            for j, t in enumerate(taps):
                lvl = self.p43_lateral_levels[j]
                out[lvl] = out[lvl] + F.interpolate(
                    t, size=out[lvl].shape[-2:], mode='bilinear', align_corners=False)
            return out
        if self.p43_lateral is None:
            return pyramid
        out = list(pyramid)
        for j, proj in enumerate(self.p43_lateral):
            lvl = self.p43_lateral_levels[j]
            t = proj(taps[j])
            out[lvl] = out[lvl] + F.interpolate(
                t, size=out[lvl].shape[-2:], mode='bilinear', align_corners=False)
        return out

    def _apply_detail_branch(self, pyramid: List[torch.Tensor]) -> List[torch.Tensor]:
        """[DETAIL_BRANCH] 세부 가지 게이트 잔차를 FPN pyramid 에 더한다.

        `self._detail_feats`(모달 합산된 레벨별 fpn_dim 특징, forward 에서 1회 계산·
        캐시)를 stride-4/8 레벨에 `pyr[l] + tanh(g_l)·detail[l]` 로 얹는다. off(모듈
        미생성) 또는 detail 미계산이면 pyramid 를 그대로 돌려준다(no-op).

        SimpleFPN 은 [s4, s8, s16, s32] 순서라 pyramid[0] 이 최고해상도다 — 그
        불변식을 assert 로 지키고, DetailStem 이 계산한 stride→pyramid 인덱스 매핑을
        그대로 소비한다(TAPS 의 p43_lateral 과 독립 경로)."""
        if self.detail is None or self._detail_feats is None:
            return pyramid
        # 순서 불변식: index 0 이 가장 조밀(stride-4)해야 stride→index 매핑이 맞다.
        assert pyramid[0].shape[-1] >= pyramid[1].shape[-1], (
            "[DETAIL] SimpleFPN pyramid 순서가 [s4, s8, ...] 이 아니다 — "
            "stride→레벨 매핑 전제가 깨졌다.")
        g = torch.tanh(self.detail.gate)
        out = list(pyramid)
        for li, idx in enumerate(self.detail.pyr_index):
            assert 0 <= idx < len(out), (
                f"[DETAIL] pyramid 레벨 인덱스 {idx} 범위 밖(레벨 {len(out)}개).")
            d = self._detail_feats[li]
            out[idx] = out[idx] + g[li] * F.interpolate(
                d, size=out[idx].shape[-2:], mode='bilinear', align_corners=False)
        return out

    def _apply_boundary_refine(self, pyramid: List[torch.Tensor]
                               ) -> List[torch.Tensor]:
        """[BOUNDARY_REFINE/R1] depth 에지-prior 로 FPN 레벨을 정제한다.

        `self._brefine_depth`(forward 에서 캐시한 depth 모달 텐서)의 Sobel 에지를
        경계 prior 로 stride-4(/8) 레벨에 얹는다(boundary_refine.py). off(모듈 미생성)
        또는 depth 미캐시면 pyramid 를 그대로 돌려준다(no-op, byte-동일). detail·p43
        lateral 과 독립 경로이며, 픽셀 헤드 직전(이 함수가 _decode 의 마지막 정제)이다.
        추론 시에도 동일 경로(추론 전용 후처리 아님)."""
        if self.boundary_refine is None or self._brefine_depth is None:
            return pyramid
        return self.boundary_refine(pyramid, self._brefine_depth)

    def _apply_hires_adapter(self, pyramid: List[torch.Tensor]) -> List[torch.Tensor]:
        """[HIRES_ADAPTER] 고해상 어댑터 출력을 FPN pyramid 에 **그대로** 더한다.

        `self._hires_feats`(forward/det 경로에서 1회 계산·캐시한 [s4,s8,s16,s32]
        fpn_dim 레벨)를 레벨별로 더한다 — 게이트·스칼라 없음(E17 반증 축). SimpleFPN
        pyramid 와 레벨 크기가 다르면(32 비배수 입력) bilinear 로 정렬한 뒤 더한다.
        off(모듈 미생성) 또는 미계산이면 pyramid 를 그대로 돌려준다(no-op, byte-동일).
        `_decode` 가 두 번 불리는 경로(CEFR two-pass)에서 같은 캐시를 재사용한다."""
        if self.hires is None or self._hires_feats is None:
            return pyramid
        if self.hires_infer_mode == 'off':
            return pyramid
        assert len(self._hires_feats) == len(pyramid), (
            f"[HIRES] 어댑터 레벨 수({len(self._hires_feats)})가 pyramid "
            f"레벨 수({len(pyramid)})와 다르다.")
        out = list(pyramid)
        for idx in range(len(out)):
            f = self._hires_feats[idx]
            if f.shape[-2:] != out[idx].shape[-2:]:
                f = F.interpolate(f, size=out[idx].shape[-2:],
                                  mode='bilinear', align_corners=False)
            out[idx] = out[idx] + f
        return out

    def _apply_trunk_exp(self, fused: torch.Tensor,
                         feats: List[torch.Tensor]) -> torch.Tensor:
        """[P39-V1/P39.1-R1] modal subspace restoration — seg/det 공용 단일
        경로. (감사 2026-07-21: det seam 2곳이 gated_mlp 모드에서 tanh(γ)
        게이트를 생략해 seg와 다른 trunk를 만들던 버그의 수정 — 결선을 한
        곳으로 모아 재발 차단.)

        [A/B trunk] FUSION.TRUNK: xattn 이면 per-modal 변환만 cross-attention
        으로 갈아끼운다. 합산(tanh(γ) 게이트 잔차)·출력 shape·ablation 플래그는
        gated_mlp 와 동일하다.

        [N2] FUSION.TRUNK: mean 이면 게이트 융합 출력 fused를 per-modal 산술
        평균(MeanFusionTrunk, 파라미터 0)로 교체한다 — MLE-SAM 재현 baseline.
        p39_trunkexp_off 토글이 mean 팔에서도 '트렁크(=평균 교체) 제거'로
        같은 뜻을 갖는다(끄면 게이트 융합 fused로 돌아간다)."""
        if self.p39_trunkexp_off:
            return fused
        if self.trunk_mean is not None:
            return self.trunk_mean(fused, feats)
        if self.trunk_xattn is not None:
            return self.trunk_xattn(fused, feats, self.trunk_gamma)
        if self.trunk_exp is None:
            return fused
        if self.trunk_gamma is not None:
            return fused + sum(
                torch.tanh(self.trunk_gamma[i]) * self.trunk_exp[i](f)
                for i, f in enumerate(feats))
        return fused + sum(proj(f) for proj, f in zip(self.trunk_exp, feats))

    def _vicreg_loss(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """[P39.1-R2] VICReg var+cov on per-modality tokens (VICRegL-style,
        dense). per-GPU, fp32, token-subsampled — restores collapsed branch
        rank (P39 lidar eff.rank 4.7 vs P38 24.7). Pre-scaled by λ and the
        per-modality weight (lidar emphasized)."""
        total = feats[0].new_zeros((), dtype=torch.float32)
        # 감사 2026-07-21: trainer autocast(bf16) 아래에서 covariance 행렬곱이
        # bf16으로 계산되던 것을 fp32로 강제 (docstring 계약 준수).
        with torch.autocast(device_type=feats[0].device.type, enabled=False):
            for i, f in enumerate(feats):
                w = self.p391_vicreg_w[i]
                if w <= 0:
                    continue
                z = f.flatten(2).transpose(1, 2).reshape(-1, f.shape[1]).float()
                M = z.shape[0]
                k = min(self.p391_vicreg_tokens, M)
                if k < M:
                    z = z[torch.randint(0, M, (k,), device=z.device)]
                z = z - z.mean(0, keepdim=True)
                l_var = F.relu(1.0 - torch.sqrt(z.var(0) + 1e-4)).mean()
                C = (z.T @ z) / max(z.shape[0] - 1, 1)
                d = C.shape[0]
                l_cov = (C.pow(2).sum() - C.diagonal().pow(2).sum()) / d
                total = total + w * (self.p391_vicreg_lvar * l_var
                                     + self.p391_vicreg_lcov * l_cov)
        return total

    def _fcr_loss(self, fused: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
        """[P41-F1] Fused Class-alignment Regularizer: fused의 between-class 분산비
        η²=tr(Sb)/tr(St)를 최대화(손실 = −η²). Phase-0에서 fused η²=0.35(저-task정렬) +
        img 과지배로 측정된 deficit을 **주손실 레벨**에서 직접 교정(frozen 백본이라 loss-lever만
        유효). 키1 준수(aux 손실, zero-init 잔차 아님). trainer bf16 autocast 하에서 fp32 강제."""
        B, D, h, w = fused.shape
        with torch.autocast(device_type=fused.device.type, enabled=False):
            f = fused.float().permute(0, 2, 3, 1).reshape(-1, D)          # (B*h*w, D)
            gt = F.interpolate(gt_mask.unsqueeze(1).float(), size=(h, w),
                               mode='nearest').squeeze(1).long().reshape(-1)
            keep = gt != 255
            f, gt = f[keep], gt[keep]
            if f.shape[0] < 2:
                return fused.new_zeros(())
            mu = f.mean(0, keepdim=True)
            tr_st = (f - mu).pow(2).sum()
            tr_sb = fused.new_zeros(())
            for c in torch.unique(gt):
                fc = f[gt == c]
                tr_sb = tr_sb + fc.shape[0] * (fc.mean(0) - mu[0]).pow(2).sum()
            return -(tr_sb / (tr_st + 1e-6))                              # η² 최대화

    # ── [P40-F1] rel(img) 분포 링버퍼 ────────────────────────────────────
    @torch.no_grad()
    def _rca_buf_push(self, v: torch.Tensor) -> None:
        """최근 관측한 r_img 값을 원형 버퍼에 적재.

        비유한 값은 걸러낸다. NaN이 하나라도 들어가면 torch.quantile이 NaN을
        반환하고 `r_img <= NaN`이 전부 False가 되어, 그 NaN이 밀려날 때까지
        (BS1이면 buf_size 스텝) RCA가 **조용히** 꺼진다.
        """
        v = v.detach().flatten().to(self._rca_buf.dtype)
        v = v[torch.isfinite(v)]
        n = int(v.numel())
        if n == 0:
            return
        size = self.rca_buf_size
        if n >= size:                      # 한 스텝이 버퍼보다 크면 최신분만
            self._rca_buf.copy_(v[-size:])
            self._rca_buf_ptr.fill_(0)
            self._rca_buf_n.fill_(size)
            return
        ptr = int(self._rca_buf_ptr)
        idx = (torch.arange(n, device=v.device) + ptr) % size
        self._rca_buf[idx] = v
        self._rca_buf_ptr.fill_((ptr + n) % size)
        self._rca_buf_n.fill_(min(int(self._rca_buf_n) + n, size))

    @torch.no_grad()
    def _rca_threshold(self) -> Optional[torch.Tensor]:
        """버퍼가 충분히 찼을 때만 경험적 분위수를 반환, 아니면 None.

        버퍼는 원형이지만 가득 차기 전에는 앞에서부터 채워지므로 `[:n]`이
        정확히 유효 구간이고, 가득 찬 뒤에는 n == size라 전체가 된다.
        """
        n = int(self._rca_buf_n)
        if n < self.rca_min_fill:
            return None
        return torch.quantile(self._rca_buf[:n], self.rca_quantile)

    def _decode(self, fused: torch.Tensor, routed: Optional[torch.Tensor],
                pyramid_out: Optional[List[torch.Tensor]] = None):
        """Shared FPN + head (+ [P36] router residual) → (logits@stride4, feat).

        [P36] router-refined residual: per-class routed aux logits added to
        the head output. router_alpha is zero-init → identical to the
        router-off path at start (collapse-safe); grads reach alpha, the
        router heads AND the aux decoders through this decision path.

        `pyramid_out`, when given, receives the (P43-lateral-augmented) pyramid
        so the [P43] mask-cls head can read the SAME trunk levels the pixel
        head just consumed — the only thing the two heads share."""
        if self.hires_infer_mode == 'recombine' and self.hires is not None:
            # [HIRES] 공통 FPN은 한 번만 계산하고 dense/query 입력을 분리한다.
            base = self._apply_detail_branch(self._apply_p43_lateral(self.fpn(fused)))
            pyr_on = self._apply_boundary_refine(self._apply_hires_adapter(base))
            pyr_off = self._apply_boundary_refine(list(base))
            logits_off, _ = self.head(pyr_off)
            _, m_feat_on = self.head(pyr_on)
            if pyramid_out is not None:
                pyramid_out.extend(pyr_on)
            logits = logits_off
            m_feat = m_feat_on
            if routed is not None:
                logits = logits + self.fusion.router_alpha * F.interpolate(
                    routed, size=logits.shape[-2:], mode='bilinear', align_corners=False)
            return logits, m_feat
        pyramid = self._apply_boundary_refine(
            self._apply_hires_adapter(
                self._apply_detail_branch(
                    self._apply_p43_lateral(self.fpn(fused)))))  # [DETAIL/HIRES/BREFINE] (no-op if off)
        if pyramid_out is not None:
            pyramid_out.extend(pyramid)
        logits, m_feat = self.head(pyramid)
        if routed is not None:
            logits = logits + self.fusion.router_alpha * F.interpolate(
                routed, size=logits.shape[-2:], mode='bilinear', align_corners=False)
        return logits, m_feat

    def _check_hires_infer_mode(self):
        """[HIRES] 추론 전용 고해상 경로 모드의 유효성을 검사한다."""
        if self.hires_infer_mode not in ('on', 'off', 'recombine'):
            raise ValueError(
                f"[HIRES] hires_infer_mode={self.hires_infer_mode!r}: "
                "'on', 'off', 'recombine' 중 하나여야 한다.")
        if self.hires_infer_mode != 'on' and self.training:
            raise ValueError(
                f"[HIRES] hires_infer_mode={self.hires_infer_mode!r}는 "
                "추론 전용이므로 model.eval() 이후에만 사용할 수 있다.")
        if self.hires_infer_mode != 'on' and self.hires is None:
            raise ValueError(
                f"[HIRES] hires_infer_mode={self.hires_infer_mode!r}는 "
                "고해상 어댑터가 활성화된 모델에서만 사용할 수 있다.")

    def _check_p39_ablation_flags(self):
        """추론-시 ablation 플래그 정합성 검사 (조용한 실패 금지).

        p39_query_off는 기존 동작(무해한 no-op 포함)을 그대로 둔다. 새로 추가된
        p39_dense_off만 (a) query_off와 동시 지정(logits≡0 → 무의미) (b) arbiter/
        m2f 부재로 플래그가 무시되는 경로에서 에러를 던진다 — 무시된 채 Δ=0이
        나오면 "dense 없이도 된다"는 정반대 오판을 부른다."""
        if not self.p39_dense_off:
            return
        if self.p39_query_off:
            raise ValueError(
                'p39_query_off와 p39_dense_off를 동시에 켤 수 없다 — 두 경로를 모두 '
                '지우면 logits가 0이 되어 측정이 무의미하다. 하나씩 켜라.')
        if self.arb_lambda is None or self.m2f is None:
            raise ValueError(
                'p39_dense_off는 P39-V5 arbiter(arb_lambda) + m2f 쿼리 헤드가 모두 '
                '있는 모델에서만 의미가 있다 (legacy β 잔차 경로에는 query-only 턴이 '
                f'없다). arb_lambda={"O" if self.arb_lambda is not None else "X"}, '
                f'm2f={"O" if self.m2f is not None else "X"}.')

    # ── [E4] 혼동 쌍 margin — 쌍 확정/조회 + 손실 ────────────────────────────
    def p46_cm_needs_auto(self) -> bool:
        """auto_val_k<k> 모드인가(트레이너가 혼동행렬로 쌍을 확정해야 하는가)."""
        return bool(getattr(self, 'p46_cm_enable', False)
                    and self._cm_auto_k is not None)

    def p46_cm_armed(self) -> bool:
        return bool(getattr(self, 'p46_cm_enable', False)
                    and int(self._cm_armed) > 0)

    @torch.no_grad()
    def set_confusion_pairs(self, pairs: torch.Tensor) -> None:
        """[E4] 혼동 쌍 (P,2) long을 버퍼에 심고 arm한다. 트레이너가 명시 리스트
        해석 직후(setup) 또는 auto 혼동행렬 확정 직후(warmup 후 첫 epoch 종료)에
        1회 호출한다. 전 rank가 **같은** 텐서로 호출해야 한다(auto는 rank0 계산 →
        broadcast). 남는 행은 -1로 두어 손실 계산에서 제외한다."""
        p = pairs.to(dtype=torch.long, device=self._cm_pairs.device)
        n = min(int(p.shape[0]), int(self._cm_pairs.shape[0]))
        self._cm_pairs[:n] = p[:n]
        if n < self._cm_pairs.shape[0]:
            self._cm_pairs[n:] = -1
        self._cm_armed.fill_(1)
        self._last_cm_pairs = [(int(a), int(b))
                               for a, b in self._cm_pairs.tolist()
                               if a >= 0 and b >= 0]

    def _cm_valid_pairs(self) -> List[Tuple[int, int]]:
        return [(int(a), int(b)) for a, b in self._cm_pairs.tolist()
                if a >= 0 and b >= 0]

    def _p46_confusion_margin(self, feats, m_feat, fused, logits, gt_mask):
        """[E4] 혼동 쌍 margin 손실(pre-λ). armed·활성 조건은 호출부에서 검사한다."""
        pairs = self._cm_valid_pairs()
        if not pairs:
            return None
        if self.p46_cm_source == 'logit':
            return self._cm_loss_logit(logits, gt_mask, pairs)
        return self._cm_loss_proto(feats, m_feat, fused, gt_mask, pairs)

    def _cm_loss_logit(self, logits, gt_mask, pairs):
        """SOURCE=logit: GT=c 픽셀에서 (logit_c − logit_j) 마진을 hinge로 벌린다.
        logits는 head 해상도(B,K,h,w) — gt를 그 해상도로 nearest 다운샘플한다."""
        Hq, Wq = logits.shape[-2:]
        gt_q = F.interpolate(gt_mask.unsqueeze(1).float(), size=(Hq, Wq),
                             mode='nearest').squeeze(1).long()
        with torch.autocast(device_type=logits.device.type, enabled=False):
            lg = logits.float()
            g = gt_q.reshape(-1)
            losses = []
            for c, j in pairs:
                sel = g == c
                if not bool(sel.any()):
                    continue
                # 컬럼 c,j만 먼저 취해 (B,h,w) 차분 → mask (n,K) 사본을 피한다.
                diff = (lg[:, c] - lg[:, j]).reshape(-1)[sel]        # (n,)
                losses.append(F.relu(self.p46_cm_margin - diff).mean())
            if not losses:
                return logits.new_zeros(())
            return sum(losses) / len(losses)

    def _cm_loss_proto(self, feats, m_feat, fused, gt_mask, pairs):
        """SOURCE=proto: C-3 bank prototype을 앵커로 pair_margin. permodal이면
        센서별 bank로 각각 계산해 유효 센서 평균, 단일 bank면 그 bank 하나."""
        if self.p46_proto_permodal is not None:
            per = []
            for i in range(self.num_modalities):
                li, n = self.p46_proto_permodal[i].pair_margin(
                    feats[i], gt_mask, pairs, self.p46_cm_margin)
                if n > 0:
                    per.append(li)
            return (sum(per) / len(per)) if per else None
        _pf = m_feat if self.p46_proto_src == 'mfeat' else fused
        li, n = self.p46_proto.pair_margin(
            _pf, gt_mask, pairs, self.p46_cm_margin)
        return li if n > 0 else None

    # ── [P55] 게이트 로깅 스냅샷 + leave-one-out 타깃용 융합-헤드 재실행 ────────
    def _p55_stash(self, r_token: torch.Tensor, r_scalar: torch.Tensor):
        """게이트 통계(붕괴 감시)를 CPU 스냅샷으로 남긴다. 학습 영향 0."""
        with torch.no_grad():
            rt = r_token.detach().float()
            self._last_p55_r_scalar = r_scalar.detach().float().cpu()
            _per_img = rt.mean(dim=(-1, -2))                  # (B,M)
            _batch_std = (_per_img.std(dim=0) if rt.shape[0] > 1
                          else torch.zeros(rt.shape[1]))      # B=1 이면 std 미정 → 0
            self._last_p55_stats = {
                'r_mean_per_modal': rt.mean(dim=(0, 2, 3)).cpu().tolist(),
                'r_spatial_std_per_modal': rt.std(dim=(-1, -2)).mean(dim=0).cpu().tolist(),
                'r_batch_std_per_modal': _batch_std.cpu().tolist(),
            }
            if not self.training:
                self._last_p55_r_token = rt.cpu()

    @torch.no_grad()
    def p55_fused_seg_logits(self, feats: List[torch.Tensor],
                             zero_idx: Optional[int] = None) -> torch.Tensor:
        """[P55-loo] η̂=0(항등) 융합 + 트렁크 + 픽셀 헤드로 세그 로짓(B,K,H',W')을 낸다.

        학습된 fusion/트렁크/헤드를 그대로 재사용한다(인코더 재실행 없음 — 캐시한 feats
        를 쓴다). zero_idx 를 주면 그 모달의 융합 입력 토큰을 0 으로 만든다. m2f/p43 는
        건너뛴다(loo 타깃은 모달 중요도 순위만 재면 되므로 픽셀 헤드로 충분 — 문서화).
        loo 팔(target: loo) 전용이며 no_grad 라 학습 경로에 영향이 없다."""
        f = list(feats)
        if zero_idx is not None:
            f[zero_idx] = torch.zeros_like(f[zero_idx])
        B, C, h, w = f[0].shape
        M = len(f)
        qp = {'eta_scalar': f[0].new_zeros(B, M),
              'eta_token': f[0].new_zeros(B, M, h, w)}
        fused, aux = self.fusion(f, None, epoch=self._current_epoch, qaf_pred_in=qp)
        routed = aux.pop('routed_logits', None)
        fused = self._apply_trunk_exp(fused, f)
        logits, _ = self._decode(fused, routed)
        return logits

    @torch.no_grad()
    def _p56b_range_map(self, batched_input: List[torch.Tensor],
                        hw: Tuple[int, int]):
        """[P56-B] stride-16 토큰 거리 맵 + 유효 마스크 생성 (거리 편향용).

        SOURCE(기본 depth→lidar) 우선순위대로, 이미지(배치 원소)마다 첫 번째로
        '존재'하는 모달을 쓴다. 존재 판정 = 그 모달 텐서가 전부 0 이 아님(Degrader·
        NM 결측은 정규화 후 정확히 0 텐서다).

        depth: 로더가 /255 만 한 [0,1] HHA 3채널(`deliver.py` 가 /hha 폴더를 읽음).
          **채널 0 만** 쓴다: 실측(cloud/test/MAP_7_point92/051850_depth_front.png)에서
          채널 0 은 하늘 242·노면 2 로 거리에 단조(증가), 채널 1 은 높이(하늘 232·노면 10),
          채널 2 는 각도(≈127 상수)라 채널 평균은 거리에 단조가 아니다(검수 정정 2026-09-30).
          거리 편향은 |log r_i − log r_j| (대칭)만 쓰므로 이미지별 단조 변환은 토큰 순서를
          보존한다 → 역변환 없이 채널 0 의 stride-16 평균을 거리 대용값으로 쓴다. 모든 토큰 유효.
        lidar: 희소 투영([0,1], 0=무반환). 토큰값 = 16×16 패치 안 **반환(0 아님)**
          화소 평균, 반환 화소가 없으면 그 토큰 무효.
        반환: (range_map (B,1,h,w) ≥0, valid (B,1,h,w) bool)."""
        h, w = int(hw[0]), int(hw[1])
        B = batched_input[0].shape[0]
        dev = batched_input[0].device
        r = batched_input[0].new_zeros(B, 1, h, w)
        valid = torch.zeros(B, 1, h, w, dtype=torch.bool, device=dev)
        eps = 1e-6
        for b in range(B):
            for src in self.p56b_source:
                if src not in self.modalities:
                    continue
                xb = batched_input[self.modalities.index(src)][b]      # (C,H,W)
                if float(xb.abs().sum()) <= self._p56b_eps_present:    # 결측(전부 0)
                    continue
                if src == 'lidar':
                    val = xb.mean(dim=0)                               # (H,W)
                    ret = (xb.abs().sum(dim=0) > 0).float()            # 반환 화소
                    num = F.adaptive_avg_pool2d((val * ret)[None, None], (h, w))[0, 0]
                    den = F.adaptive_avg_pool2d(ret[None, None], (h, w))[0, 0]
                    vb = den > 0
                    rb = torch.where(vb, num / den.clamp_min(eps),
                                     torch.zeros_like(num)).clamp_min(0.0)
                else:                                                  # depth(HHA) 등
                    mch = xb[0:1][None]                                # (1,1,H,W) HHA 채널 0(거리 단조)
                    rb = F.adaptive_avg_pool2d(mch, (h, w))[0, 0].clamp_min(0.0)
                    vb = torch.ones(h, w, dtype=torch.bool, device=dev)
                r[b, 0] = rb
                valid[b, 0] = vb
                break                                                  # 첫 존재 소스 채택
        return r, valid

    def forward(self, batched_input: List[torch.Tensor], multimask_output: bool = True,
                gt_mask: Optional[torch.Tensor] = None,
                qaf_labels: Optional[dict] = None,
                sga_clean: Optional[List[torch.Tensor]] = None):
        if self.hires_infer_mode != 'on':
            self._check_hires_infer_mode()
        # `multimask_output` kept for call-site compatibility with the SAM2 fleet.
        self._last_dropped_modality = None
        x = self._maybe_drop_modality(batched_input)
        x = self._p42_mask_img(x)                          # [P42-M1] 조건부 img 마스킹
        x = self._p44_local_mask(x)                        # [P44-B3] 국소 img 마스킹
        # [DRN-261228-02] SPARSE_SPLAT — 가까운 점 우선 모으기. both=백본·고해상 두 경로,
        # vit=백본 입력만, hires=고해상 입력만 바꾼다. off(None)면 x_enc=x_hi=x 로 baseline.
        x_enc, x_hi = x, x
        if self.sparse_splat is not None:
            xs = self.sparse_splat(x)
            if self.sparse_splat_apply == 'both':
                x = xs; x_enc = x_hi = xs
            elif self.sparse_splat_apply == 'vit':
                x_enc = xs
            else:
                x_hi = xs
        H, W = x[0].shape[-2:]
        if self.p55_capture is not None:
            self.p55_capture.clear()                       # [P55] 블록 버퍼 초기화(순차 forward 캡처)
        self._sga_labels, self._sga_clean = qaf_labels, sga_clean
        try:
            feats = self._encode_all(x_enc)                # [P43-T2] taps here
        finally:
            self._sga_labels, self._sga_clean = None, None
        # [DETAIL_BRANCH] 백본과 같은 전처리 입력(마스킹/드롭 반영 후 x)으로 세부
        # 특징을 1회 계산·캐시한다. _decode 두 번(CEFR two-pass)에서 재사용하고,
        # off면 None → _apply_detail_branch 가 no-op. 학습 시 grad 는 _decode(2nd
        # pass)에서 게이트·스템·투영으로 흐른다.
        self._detail_feats = self.detail(x_hi) if self.detail is not None else None
        # [HIRES_ADAPTER] 백본과 같은 전처리 입력(마스킹/드롭 반영 후 x)으로 SPM 을 돌리고
        # _encode_all 에서 모은 탭(self._hires_taps)으로 어댑터 출력을 1회 계산·캐시한다.
        # _decode 두 번(CEFR two-pass)에서 재사용, off면 None → _apply_hires_adapter no-op.
        self._hires_feats = (self.hires(x_hi, self._hires_taps, prior=self._sga_stem_prior)
                             if self.hires is not None else None)
        # [BOUNDARY_REFINE/R1] 백본과 같은 전처리 입력(마스킹/드롭 반영 후 x)의 depth
        # 모달을 에지원으로 캐시한다. _decode 두 번(CEFR two-pass)에서 재사용, off면 None.
        self._brefine_depth = (x[self._depth_idx]
                               if self.boundary_refine is not None else None)
        if not self.training:
            self._last_per_modal_feats = [f.detach() for f in feats]
        # [P40-C1] lidar 리턴 유효성(입력 유도, 내부 신호) — RCA 가드 + 분석용
        self._rca_pick = None
        _rca_scale = None
        if self.rca_lidar_idx >= 0:
            with torch.no_grad():
                self._last_lidar_validity = (
                    x[self.rca_lidar_idx].abs().sum(1) > 1e-6).float().mean((1, 2))
        if (self.rca_enable and self.training and self.rca_img_idx >= 0
                and self.num_modalities >= 2):
            # [P40-C2] reliability-conditioned camera attenuation: 자기-추정
            # rel(img)이 **최근 관측 분포의** 하위 분위인 샘플을 확률 p(t)로
            # soft 감쇠 (α∈[amin,amax]). 임계값 출처는 링버퍼 — 배치 내
            # quantile을 쓰면 BS1에서 조건이 무력화된다(위 [P40-F1] 주석 참조).
            with torch.no_grad():
                lg = self.fusion.aux_decoders[self.rca_img_idx](
                    feats[self.rca_img_idx]).float()
                p = F.softmax(lg, dim=1)
                ent = -(p * (p + 1e-8).log()).sum(1) / math.log(lg.shape[1])
                r_img = 1.0 - ent.mean((1, 2))                      # (B,)
                p_t = self.rca_p_max * min(1.0, float(self._current_epoch)
                                           / max(self.rca_warmup_ep, 1))
                self._rca_buf_push(r_img)
                thr = self._rca_threshold()
                if thr is None:
                    # 버퍼가 덜 찼다 = 분포 추정 불가 -> 아무것도 감쇠하지 않는다.
                    # p_t가 유의미해지기 훨씬 전에 버퍼가 찬다(BS1이면 ep0의
                    # 512 스텝 만에 포화; p_t는 ep0에서만 0이고 이후 선형 증가).
                    pick = torch.zeros_like(r_img, dtype=torch.bool)
                else:
                    pick = (r_img <= thr) & (torch.rand_like(r_img) < p_t)
                if self.rca_lidar_idx >= 0:
                    # C-1 guard: lidar가 사실상 부재한 샘플은 강제하지 않는다
                    pick = pick & (self._last_lidar_validity > 0.05)
                if bool(pick.any()):
                    alpha = torch.empty_like(r_img).uniform_(
                        self.rca_alpha_min, self.rca_alpha_max)
                    _rca_scale = torch.where(pick, alpha, torch.ones_like(alpha))
                    self._rca_pick = pick
            if _rca_scale is not None:
                feats = list(feats)
                feats[self.rca_img_idx] = feats[self.rca_img_idx] \
                    * _rca_scale.view(-1, 1, 1, 1)
        # [P44-V1] 결정론적 presence 마스크 (학습 파라미터 0). 학습/추론 both —
        # 이것만이 허용된 추론 경로 변경이고 기본 off다.
        presence = None
        if self.p44_validity_renorm:
            presence = P44.presence_masks(
                x, size=feats[0].shape[-2:], img_idx=self._img_idx,
                dilate=self.p44_validity_dilate)
        # img 마스킹 정보: P44 국소 마스크(B,1,H,W)가 있으면 그것, 없으면 P42(B,)
        _img_mask = self._last_p44_mask if self._last_p44_mask is not None \
            else self._last_p42_mask
        # [P55] 다중블록 게이트 → η̂ 공급. 캡처는 _encode_all 중 hook 이 모달 순서로 쌓았다.
        _qaf_pred_in = None
        _p55_r_token = None
        if self.p55_gate is not None:
            h55, w55 = feats[0].shape[-2:]
            flat55 = self.p55_capture.collect_flat(h55, w55, self.num_modalities)
            _qaf_pred_in, _p55_r_token, _p55_r_scalar = self.p55_gate(flat55)
            self._p55_stash(_p55_r_token, _p55_r_scalar)
            # [P55-loo] 학습 시 grad 살아 있는 r 를 노출(train_p55_gate 의 BCE 항용).
            self._p55_r_token_live = _p55_r_token if self.training else None
        # [P56-B] 거리 맵(off면 None → fusion 이 기존 경로 그대로). x = 드롭·마스킹 반영 입력.
        _range_map = _range_valid = None
        if self.p56b_range_bias:
            _range_map, _range_valid = self._p56b_range_map(x, feats[0].shape[-2:])
        fused, aux = self.fusion(feats, gt_mask if self.training else None,
                                 img_mask=_img_mask, img_idx=self._img_idx,   # [P42-M1/C][P44-B3]
                                 presence=presence, epoch=self._current_epoch,
                                 qaf_labels=qaf_labels,                        # [P54-QAF]
                                 qaf_pred_in=_qaf_pred_in,                     # [P55]
                                 range_map=_range_map, range_valid=_range_valid)  # [P56-B]
        if self.training:
            aux.update(self._sga_aux)
            self._sga_aux = {}
        if (self.p55_gate is not None and self.training and self.p55_var_w > 0
                and _p55_r_token is not None):
            # [P55] anti-collapse: r 공간 std 가 floor 아래면 벌점(균등으로 밀지 않음).
            _std = _p55_r_token.float().std(dim=(-1, -2))         # (B,M)
            aux['p55_var_reg'] = self.p55_var_w * F.relu(
                self.p55_var_floor - _std).mean()
        if self.p45_fogstyle and self.training:
            # [P45-F1] img 브랜치 feature의 style을 흔들고 예측 일관성을 요구.
            # 픽셀 공간을 건드리지 않으므로 physaug 공정성 라인을 넘지 않는다.
            _al = getattr(self.fusion, '_train_aux_logits', None)
            if _al is not None and self._img_idx >= 0:
                _pert, _applied = P44.style_perturb(
                    feats[self._img_idx], self.p45_prob, self.p45_sigma)
                if float(_applied.sum()) > 0:
                    _lgp = self.fusion.aux_decoders[self._img_idx](_pert)
                    _lgc = _al[self._img_idx]
                    if self.p45_detach_clean:
                        _lgc = _lgc.detach()
                    with torch.autocast(device_type=fused.device.type, enabled=False):
                        _logp = F.log_softmax(_lgp.float(), dim=1)
                        _logc = F.log_softmax(_lgc.float(), dim=1)
                        _kl = (_logc.exp() * (_logc - _logp)).sum(1)      # (B,h,w)
                        _kl = _kl.mean(dim=(1, 2))                        # (B,)
                        aux['p45_fogstyle'] = self.p45_weight * (
                            (_kl * _applied).sum() / _applied.sum().clamp(min=1.0))
        if not self.training:
            self._last_fused_postfusion = fused.detach()   # [analysis §0.5 T3]
        if self.p41_fcr and self.training and gt_mask is not None:
            aux['fcr'] = self.p41_fcr_lambda * self._fcr_loss(fused, gt_mask)   # [P41-F1]
        if (self._rca_pick is not None and self.training
                and gt_mask is not None and self.rca_lidar_idx >= 0):
            # [P40-C3] 감쇠 샘플 한정 lidar readout 보조 CE — 감쇠만으로는
            # fusion이 "저카메라 모드 암기"로 빠질 수 있어 gradient 출구 필요.
            lg_l = self.fusion.aux_decoders[self.rca_lidar_idx](
                feats[self.rca_lidar_idx]).float()
            gt_ds = F.interpolate(gt_mask.unsqueeze(1).float(),
                                  size=lg_l.shape[-2:],
                                  mode='nearest').squeeze(1).long()
            pk = self._rca_pick
            if bool((gt_ds[pk] != 255).any()):
                aux['rca_readout'] = self.rca_readout_w * F.cross_entropy(
                    lg_l[pk], gt_ds[pk], ignore_index=255)
        if not self.training:
            al = getattr(self.fusion, '_last_aux_logits', None)
            self._last_per_modal_outputs = list(al) if al is not None else None
            gs = getattr(self.fusion, '_last_gate_spatial', None)
            self._last_uamm_spatial = (
                [gs[i].float().cpu().numpy() for i in range(gs.shape[0])]
                if gs is not None else None)
        routed = aux.pop('routed_logits', None)     # [P36] consumed here, not by trainer
        cefr_ctx = aux.pop('cefr_ctx', None)        # [P37a] consumed here, not by trainer
        if cefr_ctx is not None:
            # [P37a] two-pass CEFR flow (shared FPN+head weights, two calls):
            #   pass 1 (unchanged P36 path, no_grad — logits1 feeds only the
            #   DETACHED q) → q_k(s)=softmax_k(logits1), avg-pooled to stride 16
            #   → CEFR class-expected routing over POST-attention fused tokens
            #   → feature-level blend fused_final=(1−σ(a))·gate_fused+σ(a)·fused'
            #   (a init −4, σ≈0.018 → byte-near P36 start) → pass 2 = final.
            with torch.no_grad():
                logits1, _ = self._decode(fused, routed)
                q = F.softmax(logits1.float(), dim=1)
                q = F.adaptive_avg_pool2d(q, fused.shape[-2:])
            fused_p, _, cefr_reg = self.fusion.cefr(
                cefr_ctx['fused_tokens'], cefr_ctx['rel_cal'],
                cefr_ctx['log_post'], q, self._current_epoch)
            mix = torch.sigmoid(self.fusion.cefr.a)
            fused = (1.0 - mix) * fused + mix * fused_p
            if self.training and cefr_reg is not None:
                aux['cefr_reg'] = cefr_reg          # trainer adds to total loss
        fused = self._apply_trunk_exp(fused, feats)
        if self.training and self._ret_fused_prehead:
            aux['fused_prehead'] = fused
        if self.p391_vicreg and self.training:
            aux['vicreg'] = self._vicreg_loss(feats)    # [P39.1-R2] pre-scaled
        if not self.training:
            self._last_fused_prehead = fused.detach()      # [analysis §0.5 T5]
            self._check_p39_ablation_flags()   # m2f 부재 경로까지 커버하려 여기서
        # [P43] the mask-cls head reads the pyramid the pixel head just used.
        _p43_run = (self.p43 is not None and not self.p43_m2f_off
                    and (self.training or self.p43_eval_head
                         or self.p43_sem_source != 'pixel'))
        _pyr: List[torch.Tensor] = []
        logits, m_feat = self._decode(fused, routed, _pyr if _p43_run else None)
        self._last_p43_out = None
        if _p43_run:
            # levels COARSE FIRST: {1/32, 1/16, 1/8}; mask features = 1/4.
            p43_out = self.p43([_pyr[3], _pyr[2], _pyr[1]], _pyr[0])
            if self.training and gt_mask is not None:
                # INDEPENDENT primary loss. It is NOT added to `logits` — the
                # pixel head's CE never sees the query branch (실패-키 1).
                aux['p43_mask_loss'] = self._p43_lambda_now() * self.p43.losses(
                    p43_out, gt_mask)
            elif not self.training:
                self._last_p43_out = p43_out
                if self.p43_sem_source != 'pixel':
                    # EVAL-ONLY analysis path (T-3). Training always decodes the
                    # pixel head alone, whatever SEM_SOURCE says.
                    sem_q = self.p43.semantic_scores(p43_out)
                    logits = sem_q if self.p43_sem_source == 'query' \
                        else logits + sem_q
        token_logits = None
        if self.classtoken is not None:
            # [P37b] class-token residual: mask-embedding dot-product logits at
            # stride 4, added to the head output scaled by the ZERO-INIT beta →
            # exactly equal to the classtoken-off path at init (collapse-safe).
            # CEFR와 합성 시 classtoken은 blend된 fused_final을 본다(의도된 결합).
            token_logits = self.classtoken(fused, m_feat)   # (B, K, H/4, W/4)
            logits = logits + self.classtoken.beta * token_logits
        if self.m2f is not None:
            m2f_out = self.m2f(
                fused, m_feat,
                modal_feats=feats if self.m2f.use_modal_src else None)  # [P39-V2]
            if self._m2f_capture:
                self._last_m2f_out = m2f_out    # [PQ] eval-only stash, read-only
            sem_q = self.m2f.semantic_scores(m2f_out)       # (B, K, H/4, W/4)
            if self.arb_lambda is not None:
                # [P39-V5] compete-and-arbitrate (β 잔차 대체): per-class Λ로
                # 스케일한 query semantic을 학습 시 path dropout으로 경쟁시킨다
                # (25% dense-only / 25% query-only / 50% combined) — 어느 경로도
                # 주 손실 무임승차(no-op 고착, 키1)가 불가능. 추론은 항상 결합.
                q_scaled = F.softplus(self.arb_lambda).view(1, -1, 1, 1) * sem_q
                if self.p39_query_off:
                    q_scaled = q_scaled * 0.0
                if self.training:
                    p = self.p39_path_dropout_p
                    # [P46] 보조 branch는 주 forward의 추첨을 그대로 재생한다
                    # (DDP unused-param 집합 일치 — __init__ 주석 참조).
                    if self._p46_replay_path and self._p46_last_path_r is not None:
                        r = self._p46_last_path_r
                    else:
                        r = float(torch.rand(1).item())
                        self._p46_last_path_r = r
                    if r < p:
                        pass                                # dense-only turn
                    elif r < 2.0 * p:
                        logits = q_scaled                   # query-only turn
                    else:
                        logits = logits + q_scaled
                elif self.p39_dense_off:
                    # 추론 전용 ablation: 학습의 query-only 턴과 동일한 결선.
                    # ⚠️ "제거 효과"가 아니라 **쿼리 단독 성능**을 읽는 토글.
                    logits = q_scaled
                else:
                    logits = logits + q_scaled
            else:
                # [P38] legacy zero-init beta residual (반증됨 — arbiter 권장)
                logits = logits + self.m2f.beta * sem_q
            if self.training and gt_mask is not None:
                aux['m2f_loss'] = self.m2f_loss_w * self.m2f.losses(
                    m2f_out, m_feat, gt_mask)
        if (self.arb_lambda is not None and self.training
                and routed is not None and gt_mask is not None):
            # [P39-V5] router 직접 감독: 결정경로 의존(co-adaptation)이 아니라
            # 자립 기여로 학습시킨다 (키2). routed 해상도에서 CE.
            gt_r = F.interpolate(gt_mask.unsqueeze(1).float(),
                                 size=routed.shape[-2:],
                                 mode='nearest').squeeze(1).long()
            aux['router_ce'] = self.p39_router_ce_w * ce_ignore255(
                routed.float(), gt_r)
        if (self.p44_hard_pixel_aux and self.training and gt_mask is not None
                and self._last_p44_mask is not None):
            # [P44-M3] 마스킹 영역에서 **fused가 지금 틀린 픽셀**에 한해 생존 모달의
            # aux CE를 집중시킨다(MCRM 2603.17705 hard-pixel). correctness 마스크는
            # detach — 손실이 "틀림 판정" 자체를 학습하지 않게.
            _al = getattr(self.fusion, '_train_aux_logits', None)
            if _al is not None:
                Hq, Wq = logits.shape[-2:]
                gt_q = F.interpolate(gt_mask.unsqueeze(1).float(), size=(Hq, Wq),
                                     mode='nearest').squeeze(1).long()
                with torch.no_grad():
                    wrong = (logits.detach().float().argmax(1) != gt_q) & (gt_q != 255)
                    reg = F.interpolate(self._last_p44_mask, size=(Hq, Wq),
                                        mode='nearest')[:, 0] > 0.5
                    sel = (wrong & reg).float()
                if float(sel.sum()) > 0:
                    terms = []
                    for i in range(self.num_modalities):
                        if i == self._img_idx:
                            continue                       # 생존 모달만
                        lg_i = F.interpolate(_al[i].float(), size=(Hq, Wq),
                                             mode='bilinear', align_corners=False)
                        ce_i = F.cross_entropy(lg_i, gt_q, ignore_index=255,
                                               reduction='none')
                        terms.append((ce_i * sel).sum() / sel.sum().clamp(min=1.0))
                    if terms:
                        aux['p44_hard_aux'] = self.p44_hard_pixel_w * (
                            sum(terms) / len(terms))
        if (self.p46_proto is not None and self.training and gt_mask is not None
                and self._current_epoch >= self.p46_proto_warmup_ep):
            # [P46-C3] prototype-contrastive CE. bank 갱신은 **주 forward에서만**
            # — 보조(스타일 2-view/마스킹) branch는 갱신 없이 같은 bank로 당겨야
            # "두 도메인 view가 하나의 prototype으로 수렴"이라는 제약이 된다.
            _pf = m_feat if self.p46_proto_src == 'mfeat' else fused
            # [P52] C3-adaptive: per-class λ_c(이미 LAMBDA_MAX 포함)로 클래스별
            # 가중. off(None)면 기존 균일 λ 경로 그대로다.
            _cw = (self.c3_adaptive.lambdas(self._current_epoch)
                   if self.c3_adaptive is not None else None)
            if _cw is None:
                aux['p46_proto'] = self.p46_proto_lambda * self.p46_proto(
                    _pf, gt_mask, update=(not self._p46_replay_path))
            else:
                aux['p46_proto'] = self.p46_proto(
                    _pf, gt_mask, update=(not self._p46_replay_path),
                    class_weights=_cw)
        if (self.p46_proto_permodal is not None and self.training
                and gt_mask is not None
                and self._current_epoch >= self.p46_proto_warmup_ep):
            # [E3/C3-M] 센서별 prototype-contrastive CE. 각 센서의 per-modal 백본
            # 특징 feats[i](그래디언트 有 — 학습 경로의 live 텐서, detach 캐시가
            # 아님)에 자기 센서 bank로 같은 손실을 걸고 센서 평균을 낸다.
            # bank 갱신은 주 forward에서만(보조 branch는 update=False).
            _update = (not self._p46_replay_path)
            _snap = {}
            _terms = []
            for i in range(self.num_modalities):
                li = self.p46_proto_permodal[i](
                    feats[i], gt_mask, update=_update)
                _terms.append(li)
                _snap[self.modalities[i]] = float(li.detach())
            _proto = self.p46_proto_lambda * (sum(_terms) / len(_terms))
            # [E3] 센서 간 prototype 일치 항(AGREE_LAMBDA>0에서만). 특징 f_i를 **타
            # 센서** bank의 prototype으로 당긴다(같은 손실을 update=False로 재사용) —
            # prototype은 detach EMA라 gradient가 없으므로, 특징↔타센서-prototype
            # 당김이 "같은 클래스는 센서가 달라도 같은 prototype" 제약의 자연스러운
            # gradient 경로다. 코사인 불일치 직접 항 대신 이 방향을 택했다.
            _agree_snap = 0.0
            if self.p46_proto_agree_lambda > 0.0 and self.num_modalities >= 2:
                _pairs = []
                for i in range(self.num_modalities):
                    for j in range(self.num_modalities):
                        if i == j:
                            continue
                        _pairs.append(self.p46_proto_permodal[j](
                            feats[i], gt_mask, update=False))
                _agree = sum(_pairs) / len(_pairs)
                _agree_snap = float(_agree.detach())
                _proto = _proto + self.p46_proto_agree_lambda * _agree
            aux['p46_proto'] = _proto
            if _update:
                self._last_permodal_proto = _snap
                self._last_proto_agree = _agree_snap
        if (getattr(self, 'p46_cm_enable', False) and self.training
                and gt_mask is not None and self.p46_cm_armed()):
            # [E4] 혼동 쌍 margin. proto 소스는 C-3 bank가 채워진 뒤(warmup gate)에만
            # 의미가 있다 — 미초기화 prototype이 낀 쌍은 pair_margin이 건너뛰지만,
            # warmup 전에는 대부분 미초기화라 항이 사실상 0이다. logit 소스는 bank
            # 무관이라 armed 시점부터 바로 유효하다. `logits`는 interpolate 이전
            # head 해상도(아래 F.interpolate 전) — logit 소스가 gt와 정합한다.
            _cm_ok = (self._current_epoch >= self.p46_proto_warmup_ep
                      if self.p46_cm_source == 'proto' else True)
            if _cm_ok:
                _cm = self._p46_confusion_margin(feats, m_feat, fused, logits,
                                                 gt_mask)
                if _cm is not None:
                    aux['p46_confmargin'] = self.p46_cm_lambda * _cm
                    self._last_cm_loss = float(_cm.detach())
        if self.p47_2 is not None and self.training and gt_mask is not None:
            # [P47-2] uni-modal balance. **추가 forward 없음** — 이 forward가 이미
            # 만든 per-modal feats를 그대로 쓴다(ISSUE-028의 2-forward 문제 무관).
            # img 마스킹(P42/P44)이 걸린 픽셀은 fusion aux_ce와 같은 규약으로
            # ignore 처리한다(발견C: 0-입력에서 GT를 맞히는 장면 prior 환각 방지).
            # [P52] UniBal-adaptive: λ는 **직전 스텝까지의** L_m EMA로 정한다(관측
            # → 처방의 인과 순서) — 이번 스텝 CE는 직후 observe의 입력이 된다.
            _lam_u = (self.unibal_adaptive.lambdas(self._current_epoch)
                      if self.unibal_adaptive is not None else None)
            _u = self.p47_2(feats, gt_mask, epoch=self._current_epoch,
                            img_mask=_img_mask, img_idx=self._img_idx,
                            lambda_per_modal=_lam_u)
            if self.unibal_adaptive is not None:
                self.unibal_adaptive.observe(self.p47_2.last_ce)
            if _u is not None:
                aux['p47_2_uni'] = _u                  # pre-scaled (λ_u,m in module)
        logits = F.interpolate(logits.float(), size=(H, W),
                               mode='bilinear', align_corners=False)
        if self.training:
            if self.c3_adaptive is not None and gt_mask is not None \
                    and not self._p46_replay_path:
                # [P52] C3-adaptive: 최종 argmax↔GT 혼동 EMA 갱신. 보조 branch
                # (마스킹/스타일 변주 입력)는 train 배치 통계가 아니므로 제외.
                # eval 경로는 이 블록 자체가 존재하지 않는다(추론 그래프 불변).
                self.c3_adaptive.observe(logits, gt_mask)
            if token_logits is not None and gt_mask is not None:
                # [P37b] training-only aux CE on token_logits at 1/4 label res
                # (same downsampling convention as the fusion aux CE). Trainer
                # weights it by MODEL.CLASS_TOKEN.AUX_CE_W (default 0.4).
                gt_ds = F.interpolate(gt_mask.unsqueeze(1).float(),
                                      size=token_logits.shape[-2:],
                                      mode='nearest').squeeze(1).long()
                aux['ctd_ce'] = F.cross_entropy(token_logits.float(), gt_ds,
                                                ignore_index=255)
            return logits, m_feat, aux
        return logits, m_feat


    # ── [P43-T3] inference paths ────────────────────────────────────────────
    @torch.no_grad()
    def _p43_forward_out(self, batched_input: List[torch.Tensor]):
        """Run one eval forward with the mask-cls head forced on; return its raw
        output dict. The semantic path is untouched (SEM_SOURCE is unchanged)."""
        if self.p43 is None:
            raise RuntimeError("[P43] MODEL.P43.M2F_HEAD is off — no mask-cls head")
        if self.training:
            raise RuntimeError("[P43] call model.eval() first")
        prev = self.p43_eval_head
        self.p43_eval_head = True
        try:
            self.forward(batched_input, True)
        finally:
            self.p43_eval_head = prev
        return self._last_p43_out

    @torch.no_grad()
    def _m2f_forward_out(self, batched_input: List[torch.Tensor]):
        """[PQ] One eval forward with the M2F query output captured; returns the
        raw head dict {'cls','masks','membed',...}.

        Deliberately routed through `self.forward()` rather than through
        `extract_m2f_output()`: forward is the only path that applies the CEFR
        two-pass blend, so a hand-rolled encoder->fusion->head replay would
        silently score a DIFFERENT feature map than the semantic evaluation on
        any CEFR-enabled config. Nothing about the semantic output changes —
        `_m2f_capture` only makes forward keep a reference it already built.
        """
        if self.m2f is None:
            raise RuntimeError("[PQ] MODEL.M2F.ENABLE is off — no query head")
        if self.training:
            raise RuntimeError("[PQ] call model.eval() first")
        prev = self._m2f_capture
        self._m2f_capture = True
        try:
            self.forward(batched_input, True)
        finally:
            self._m2f_capture = prev
        out = self._last_m2f_out
        self._last_m2f_out = None          # don't pin the tensors after the read
        if out is None:                    # unreachable unless forward changes
            raise RuntimeError("[PQ] M2F output was not captured by forward()")
        return out

    def _resolve_thing_ids(self, thing_ids: Optional[Sequence[int]]) -> List[int]:
        """Explicit argument > MODEL.P43.THING_IDS > the Cityscapes/MUSES
        default. There is NO defensible default for a 25-class DELIVER model
        (DELIVER ships no panoptic protocol), so that case must be explicit."""
        if thing_ids is not None:
            return [int(t) for t in thing_ids]
        if self.p43_thing_ids:
            return [int(t) for t in self.p43_thing_ids]
        if self.num_classes == len(CITYSCAPES_TRAINIDS):
            return list(CITYSCAPES_THING_TRAINIDS)
        raise ValueError(
            f"[PQ] no thing_ids: the model has {self.num_classes} classes, which "
            "is not the 19-class Cityscapes/MUSES trainId space. Pass thing_ids "
            "explicitly (or set MODEL.P43.THING_IDS).")

    @torch.no_grad()
    def panoptic_inference(self, batched_input: List[torch.Tensor],
                           thing_ids: Optional[Sequence[int]] = None,
                           obj_thresh: float = 0.8, overlap_thresh: float = 0.8,
                           size: Optional[Sequence[int]] = None,
                           crop: Optional[Sequence[int]] = None,
                           crop_size: Optional[Sequence[int]] = None):
        """PQ path: list of (panoptic_seg (h,w) int32, segments_info).

        Dispatches on the head that is actually built:
          * MODEL.P43.M2F_HEAD on  -> the P43 MaskClsHead (unchanged behaviour)
          * else MODEL.M2F.ENABLE  -> the P38/P39 MaskQueryLiteHead — this is
            what the P39.1-rank production checkpoints carry, so it is the path
            that makes their PQ measurable at all.
          * neither                -> RuntimeError (a per-pixel head cannot
            produce instances; failing loud beats reporting a fabricated PQ).

        `thing_ids` defaults to MODEL.P43.THING_IDS, else Cityscapes/MUSES
        trainIds 11..18; everything else is stuff and merged per class.
        `size` = (H,W) to emit at label resolution. `crop`/`crop_size`
        un-letterbox first (M2F path only — see the head docstring); they are
        the geometry from tools/eval_muses_official.letterbox_valid_box.
        """
        if self.p43 is not None:
            if crop is not None or crop_size is not None:
                raise NotImplementedError(
                    "[PQ] crop/crop_size (un-letterboxing) is implemented on the "
                    "M2F path only; the P43 head keeps its 2026-07-25 behaviour.")
            out = self._p43_forward_out(batched_input)
            ids = self.p43_thing_ids if thing_ids is None else thing_ids
            return self.p43.panoptic_inference(
                out, ids, obj_thresh=obj_thresh, overlap_thresh=overlap_thresh,
                size=(tuple(size) if size is not None else None))
        if self.m2f is not None:
            out = self._m2f_forward_out(batched_input)
            return self.m2f.panoptic_inference(
                out, self._resolve_thing_ids(thing_ids),
                obj_thresh=obj_thresh, overlap_thresh=overlap_thresh,
                size=(tuple(size) if size is not None else None),
                crop=(tuple(crop) if crop is not None else None),
                crop_size=(tuple(crop_size) if crop_size is not None else None))
        raise RuntimeError(
            "[PQ] no mask-classification head is active (MODEL.P43.M2F_HEAD and "
            "MODEL.M2F.ENABLE are both off). This model is per-pixel only and "
            "cannot produce panoptic segments — PQ is structurally undefined.")

    @torch.no_grad()
    def semantic_from_queries(self, batched_input: List[torch.Tensor],
                              size: Optional[Sequence[int]] = None) -> torch.Tensor:
        """Analysis path: semantic logits assembled from the queries (B,K,H,W).

        NOT the reported semantic output — the pixel head owns mIoU. This
        exists to measure what the mask branch alone learned (the P30 vs P38 vs
        P43 3-way ablation in the proposal).
        """
        out = self._p43_forward_out(batched_input)
        sem = self.p43.semantic_scores(out)
        if size is not None:
            sem = F.interpolate(sem, size=tuple(size), mode='bilinear',
                                align_corners=False)
        return sem

    def extract_det_pyramid(self, batched_input: List[torch.Tensor]) -> List[torch.Tensor]:
        """Multi-scale pyramid for a detection head (RF-DETR / FCOS), CEFR-aware.

        Per-modality frozen-ViT+LoRA encoding -> reliability-gated fusion -> [P37a]
        the SAME two-pass CEFR feature blend as forward() (so the detection pyramid
        is built on CEFR-refined fused tokens) -> SimpleFPN. Returns the ViTDet
        pyramid *before* the seg head: [s4, s8, s16, s32], each (B, fpn_dim, h, w).

        When CEFR is off (cefr_ctx is None) this is byte-identical to the P35/P36-Det
        path. [P36] router->det residual (zero-init) is applied if the router is on.
        """
        if self.sparse_splat is not None:
            raise NotImplementedError('[SPARSE-SPLAT] 이 진입점은 지원하지 않는다')
        feats = self._encode_all(list(batched_input))
        # [DETAIL_BRANCH] det pyramid 도 seg 와 동일한 세부 잔차를 받도록 입력에서
        # 세부 특징을 계산·캐시한다(내부 _decode 호출과 최종 pyramid 모두 소비).
        self._detail_feats = (self.detail(list(batched_input))
                              if self.detail is not None else None)
        # [HIRES_ADAPTER] det pyramid 도 seg 와 동일한 고해상 잔차를 받도록 캐시(_encode_all
        # 이 _hires_taps 를 채운 뒤 입력에서 SPM 을 돌려 어댑터 출력을 계산).
        self._hires_feats = (self.hires(list(batched_input), self._hires_taps,
                                         prior=self._sga_stem_prior)
                             if self.hires is not None else None)
        # [BOUNDARY_REFINE/R1] det pyramid 도 seg 와 동일한 에지 정제를 받도록 캐시.
        self._brefine_depth = (batched_input[self._depth_idx]
                               if self.boundary_refine is not None else None)
        fused, aux = self.fusion(feats, None)
        routed = aux.get('routed_logits', None) if isinstance(aux, dict) else None
        cefr_ctx = aux.get('cefr_ctx', None) if isinstance(aux, dict) else None
        if cefr_ctx is not None:
            # pass-1 seg decode supplies only the DETACHED posterior q (reliability
            # signal); pass-2 blends CEFR-routed tokens into fused. a init -4 =>
            # sigma(a)~0.018 => at start byte-near the non-CEFR pyramid.
            with torch.no_grad():
                logits1, _ = self._decode(fused, routed)
                q = F.softmax(logits1.float(), dim=1)
                q = F.adaptive_avg_pool2d(q, fused.shape[-2:])
            fused_p, _, _ = self.fusion.cefr(
                cefr_ctx['fused_tokens'], cefr_ctx['rel_cal'],
                cefr_ctx['log_post'], q, self._current_epoch)
            mix = torch.sigmoid(self.fusion.cefr.a)
            fused = (1.0 - mix) * fused + mix * fused_p
        # [P39-V1] seg forward와 동일 순서(CEFR blend 이후)·동일 게이트로 적용
        fused = self._apply_trunk_exp(fused, feats)
        pyramid = self._apply_boundary_refine(
            self._apply_hires_adapter(
                self._apply_detail_branch(
                    self._apply_p43_lateral(self.fpn(fused)))))   # [P43-T2/DETAIL/HIRES/BREFINE] (no-op if off)
        if routed is not None and getattr(self, 'det_router_proj', None) is not None:
            r = self.det_router_proj(routed)
            pyramid = [
                p + self.det_router_alpha * F.interpolate(
                    r, size=p.shape[-2:], mode='bilinear', align_corners=False)
                for p in pyramid
            ]
        if self.classtoken is not None and getattr(self, 'det_classtoken_proj', None) is not None:
            # [P37b-Det] class-token per-class logits -> pyramid (zero-init residual).
            # feat_s4 = the seg head's stride-4 feature (from _decode), detached: det
            # loss must not train the seg head, but the class tokens + proj do train.
            with torch.no_grad():
                _, feat_s4 = self._decode(fused, routed)
            token_logits = self.classtoken(fused, feat_s4)      # (B, num_classes, H/4, W/4)
            t = self.det_classtoken_proj(token_logits)          # (B, fpn_dim, H/4, W/4)
            pyramid = [
                p + self.det_classtoken_alpha * F.interpolate(
                    t, size=p.shape[-2:], mode='bilinear', align_corners=False)
                for p in pyramid
            ]
        return pyramid


    def extract_m2f_output(self, batched_input):
        """[P38-Det] Run the M2F query head for detection: encoder -> fusion ->
        M2F queries (cls + box per query). feat_s4 (the seg head stride-4 feature)
        is taken under no_grad so det loss never trains the seg head; the M2F
        decoder, in_proj, query, cls_head and box_head train through cls+box loss.
        """
        if self.sparse_splat is not None:
            raise NotImplementedError('[SPARSE-SPLAT] 이 진입점은 지원하지 않는다')
        feats = self._encode_all(list(batched_input))
        # [DETAIL_BRANCH] feat_s4(내부 _decode)가 seg 와 같은 세부 잔차를 받도록 캐시.
        self._detail_feats = (self.detail(list(batched_input))
                              if self.detail is not None else None)
        # [HIRES_ADAPTER] feat_s4(내부 _decode)가 seg 와 같은 고해상 잔차를 받도록 캐시.
        self._hires_feats = (self.hires(list(batched_input), self._hires_taps,
                                         prior=self._sga_stem_prior)
                             if self.hires is not None else None)
        # [BOUNDARY_REFINE/R1] feat_s4(내부 _decode)가 seg 와 같은 에지 정제를 받도록 캐시.
        self._brefine_depth = (batched_input[self._depth_idx]
                               if self.boundary_refine is not None else None)
        fused, aux = self.fusion(feats, None)
        routed = aux.get('routed_logits', None) if isinstance(aux, dict) else None
        fused = self._apply_trunk_exp(fused, feats)   # seg와 동일 게이트 경로
        with torch.no_grad():
            _, feat_s4 = self._decode(fused, routed)
        # [P39-V2] let the queries attend the per-modal token union (bypasses the
        # fused rank bottleneck). Without modal_feats the head silently falls back
        # to the fused-only source, i.e. P38 behaviour.
        return self.m2f(fused, feat_s4,
                        modal_feats=feats if self.m2f.use_modal_src else None)


def build_reliadino(cfg: dict, num_classes: int) -> nn.Module:
    """Map a training-config dict (configs/*_P34_reliadino.yaml) to ReliaDINO.

    [P49-AIR] `MODEL.P49.ENABLE: true` 면 별도 클래스(p49.P49AIR)로 분기한다 —
    P49는 융합 트렁크 자체가 없어 ReliaDINO의 인자 표면에 얹을 수 없다. 키가
    없으면 이 분기는 존재하지 않는 것과 같다(기존 모델 경로 완전 무변경).
    import 는 여기서 지역으로 한다 — p49 가 이 모듈의 FPNSegHead 를 재사용하므로
    모듈 최상단에서 임포트하면 순환한다.
    """
    mc = cfg['MODEL']
    if (mc.get('P49', {}) or {}).get('ENABLE', False):
        from .p49 import build_p49
        return build_p49(cfg, num_classes)
    fus = mc.get('FUSION', {}) or {}
    ab = fus.get('ATTN_BIAS', {}) or {}
    rbias = fus.get('RANGE_BIAS', {}) or {}   # [P56-B] 거리 조건화 교차 attention
    fus_xa = fus.get('XATTN', {}) or {}      # [A/B trunk] FUSION.TRUNK: xattn 옵션
    gate = mc.get('GATE', {}) or {}
    veto = gate.get('VETO_FLOOR', {}) or {}
    cal = mc.get('CALIBRATION', {}) or {}
    cons = mc.get('CONSISTENCY', {}) or {}
    router = mc.get('ROUTER', {}) or {}
    cefr = mc.get('CEFR', {}) or {}
    ctok = mc.get('CLASS_TOKEN', {}) or {}
    m2f = mc.get('M2F', {}) or {}
    p39 = mc.get('P39', {}) or {}
    vic = p39.get('VICREG', {}) or {}
    rca = (mc.get('P40', {}) or {}).get('RCA', {}) or {}
    fcr = (mc.get('P41', {}) or {}).get('FCR', {}) or {}   # [P41] Fused Class-alignment Regularizer
    p42 = (mc.get('P42', {}) or {}).get('MASK_IMG', {}) or {}   # [P42-M1] 조건부 img 마스킹
    p43 = mc.get('P43', {}) or {}                               # [P43] PanopticDual
    taps = mc.get('TAPS', {}) or {}                             # [E1] 다중 레벨 탭 단독 토글
    detail = mc.get('DETAIL_BRANCH', {}) or {}                  # [DETAIL] 고해상도 세부 가지
    brefine = mc.get('BOUNDARY_REFINE', {}) or {}               # [R1] depth 에지-prior FPN 정제
    hires = mc.get('HIRES_ADAPTER', {}) or {}                   # [HIRES] 고해상 경로
    sga = mc.get('SGA', {}) or {}                               # [SGA] 구조 안내 어댑터
    qaf = mc.get('QAF', {}) or {}                               # [P54-QAF] 품질 인지 융합
    p55 = mc.get('P55', {}) or {}                               # [P55] 무감독 다중블록 모달 게이트
    p44 = mc.get('P44', {}) or {}                      # [P44-BMR]
    p44_lm = p44.get('LOCAL_MASK', {}) or {}           #   B-3 국소 마스킹
    p44_hp = p44.get('HARD_PIXEL_AUX', {}) or {}       #   M-3 hard-pixel aux
    p44_vr = p44.get('VALIDITY_RENORM', {}) or {}      #   V-1 presence 재정규화
    p44_mk = p44.get('MUTUAL_KL', {}) or {}            #   B-2 peer 상호증류
    p44_rc = p44.get('REL_CORR', {}) or {}             #   B-2 관계형 대응
    p45_fs = (mc.get('P45', {}) or {}).get('FOGSTYLE', {}) or {}   # [P45-F1]
    p46 = mc.get('P46', {}) or {}                      # [P46-CTR] class-transfer recovery
    p46_c3 = p46.get('C3_PROTO', {}) or {}             #   C-3 prototype consistency
    p46_cm = p46.get('CONFUSION_MARGIN', {}) or {}     #   [E4] 혼동 쌍 margin 손실
    #   C-1(RCS 샘플러)·C-2(EMA teacher masked consistency)는 모델이 아니라
    #   학습 루프의 결선이다 → train_reliadino.py가 MODEL.P46.C1_RCS/C2_MCC를 읽는다.
    p47_2 = mc.get('P47_2', {}) or {}                  # [P47-2] Uni-modal Balance (구 D-2)
    #   OGM_GE(gradient 변조)는 optimizer step 결선이라 train_reliadino.py가
    #   MODEL.P47_2.OGM_GE를 직접 읽는다 (여기서는 head/손실만 만든다).
    cmlc = mc.get('CMLC', {}) or {}                    # [P51] block-경계 cross-modal coupling
    lrc = mc.get('LORA_ROUTER', {}) or {}              # [P56-C] state_routed 라우터
    c3a = mc.get('C3_ADAPTIVE', {}) or {}              # [P52] C3 λ_c 컨트롤러
    uba = mc.get('UNIBAL_ADAPTIVE', {}) or {}          # [P52] UniBal λ_u,m 컨트롤러
    mdrop = mc.get('MODAL_DROPOUT', {}) or {}
    sinj = mc.get('SPARSE_INJECT', {}) or {}           # [DRN-261222-02] 희소 센서 주입
    ssp = mc.get('SPARSE_SPLAT', {}) or {}             # [DRN-261228-02] 가까운 점 우선 모으기
    dtk = mc.get('DEPTH_TOKENS', {}) or {}             # [DRN-261229-01] 얕은 블록 토큰 → 융합
    modals = cfg['DATASET']['MODALS']
    if (bool(mdrop.get('ENABLE', False))
            and str(((mc.get('SGA', {}) or {}).get('REL_HEAD', 'none'))).lower() != 'none'
            and bool((mc.get('SGA', {}) or {}).get('ENABLE', False))):
        # 모델이 스스로 지운 센서는 손상 라벨에 없다. 신뢰도 목표가 조용히 틀리지 않게 빌드에서 막는다.
        raise ValueError('[SGA] MODEL.SGA.REL_HEAD 는 MODEL.MODAL_DROPOUT.ENABLE=true 와 함께 쓸 수 없다.')
    raw_targets = mdrop.get('TARGETS', ['img', 'depth'])
    tgt_idx = [modals.index(t) if isinstance(t, str) else int(t)
               for t in raw_targets if (not isinstance(t, str)) or (t in modals)]
    img_size = cfg['TRAIN']['IMAGE_SIZE'][0]
    return ReliaDINO(
        num_classes=num_classes,
        modalities=modals,
        backbone=mc.get('BACKBONE_TIMM', 'vit_large_patch16_dinov3'),
        backbone_fallback=mc.get('BACKBONE_FALLBACK', 'vit_large_patch14_reg4_dinov2'),
        pretrained=mc.get('PRETRAINED_BACKBONE', True),
        img_size=img_size,
        lora_r=mc.get('LORA_R', 8),
        lora_alpha=mc.get('LORA_ALPHA', None),
        lora_mode=mc.get('LORA_MODE', 'per_modal'),          # [E-LORA]
        lora_shared_r=mc.get('LORA_SHARED_R', 8),            # [E-LORA]
        lora_residual_r=mc.get('LORA_RESIDUAL_R', 8),        # [E-LORA]
        lora_targets=mc.get('LORA_TARGETS', None),           # [E2] 기본 None=[qkv] byte-동일
        lora_router_shared_r=int(lrc.get('SHARED_R', 8)),            # [P56-C]
        lora_router_block_frac=float(lrc.get('BLOCK_FRAC', 0.25)),   # [P56-C]
        lora_router_hidden=int(lrc.get('HIDDEN', 64)),               # [P56-C]
        lora_router_per_token=bool(lrc.get('PER_TOKEN', True)),      # [P56-C]
        lora_router_apply_from_block=int(lrc.get('APPLY_FROM_BLOCK', 7)),  # [P56-C]
        fpn_dim=mc.get('FPN_DIM', 256),
        fusion_layers=fus.get('NUM_LAYERS', 2),
        fusion_heads=fus.get('NUM_HEADS', 8),
        fusion_mlp_ratio=fus.get('MLP_RATIO', 4.0),
        aux_hidden=fus.get('AUX_HIDDEN', 256),
        attn_bias=ab.get('ENABLE', True),
        lambda1_init=ab.get('LAMBDA1_INIT', 1.0),
        consistency_bias=cons.get('ENABLE', True),
        lambda2_init=cons.get('LAMBDA2_INIT', 0.5),
        gate_enable=gate.get('ENABLE', True),
        gate_tau=gate.get('TAU', 0.25),
        gate_entropy_reg=gate.get('ENTROPY_REG', 0.0),
        gate_entropy_floor=gate.get('ENTROPY_FLOOR', 0.5),
        veto_floor=veto.get('ENABLE', True),
        veto_thresh=veto.get('THRESH', 0.10),
        veto_cap=veto.get('CAP', 0.05),
        calibrate=cal.get('ENABLE', True),
        router_enable=router.get('ENABLE', False),
        router_anchor_lambda=router.get('ANCHOR_LAMBDA', 1.0),
        router_reg_mode=router.get('REG_MODE', 'decisive'),
        router_reg_lambda=router.get('REG_LAMBDA', 0.01),
        router_alpha_init=router.get('ALPHA_INIT', 0.0),
        router_hidden=router.get('HIDDEN', 64),
        cefr_enable=cefr.get('ENABLE', False),
        cefr_hidden=cefr.get('HIDDEN', 64),
        cefr_morph_init=cefr.get('MORPH_INIT', -4.0),
        cefr_anchor_posterior=cefr.get('ANCHOR_POSTERIOR', True),
        cefr_lambda1=cefr.get('LAMBDA1', 1.0),
        cefr_lambda2_target=cefr.get('LAMBDA2_TARGET', 0.5),
        cefr_lambda2_warmup_ep=cefr.get('LAMBDA2_WARMUP_EP', 10),
        cefr_reg_lambda=cefr.get('REG_LAMBDA', 0.01),
        cefr_entropy_floor=cefr.get('ENTROPY_FLOOR', 0.5),
        cefr_hinge_reg=cefr.get('HINGE_REG', 1.0),
        class_token_enable=ctok.get('ENABLE', False),
        class_token_layers=ctok.get('NUM_LAYERS', 3),
        class_token_dim=ctok.get('DIM', 256),
        class_token_heads=ctok.get('NUM_HEADS', 8),
        class_token_mlp_ratio=ctok.get('MLP_RATIO', 2.0),
        class_token_beta_init=ctok.get('BETA_INIT', 0.0),
        m2f_enable=m2f.get('ENABLE', False),
        m2f_num_queries=m2f.get('NUM_QUERIES', 100),
        m2f_num_layers=m2f.get('NUM_LAYERS', 6),
        m2f_dim=m2f.get('DIM', 256),
        m2f_num_heads=m2f.get('NUM_HEADS', 8),
        m2f_mlp_ratio=m2f.get('MLP_RATIO', 2.0),
        m2f_beta_init=m2f.get('BETA_INIT', 0.0),
        m2f_w_cls=m2f.get('W_CLS', 2.0),
        m2f_w_bce=m2f.get('W_BCE', 5.0),
        m2f_w_dice=m2f.get('W_DICE', 5.0),
        m2f_no_obj_w=m2f.get('NO_OBJ_W', 0.1),
        m2f_points=m2f.get('POINTS', 12544),
        m2f_deep_supervision=m2f.get('DEEP_SUPERVISION', True),
        m2f_loss_w=m2f.get('LOSS_W', 0.5),
        m2f_src_modal=(str(m2f.get('SRC', 'fused')).lower() == 'modal'),
        m2f_anchored=m2f.get('ANCHORED', False),
        m2f_point_quota=m2f.get('POINT_QUOTA', 0),
        p39_trunk_exp=p39.get('TRUNK_EXP', False),
        p39_trunk_mode=p39.get('TRUNK_MODE', 'linear'),
        p39_trunk_hidden=p39.get('TRUNK_HIDDEN', 256),
        fusion_trunk=fus.get('TRUNK', 'gated_mlp'),
        xattn_layers=fus_xa.get('LAYERS', 1),
        xattn_heads=fus_xa.get('NUM_HEADS', 8),
        xattn_mlp_ratio=fus_xa.get('MLP_RATIO', 4.0),
        xattn_ls_init=fus_xa.get('LS_INIT', 1.0),
        xattn_gamma_init=fus_xa.get('GAMMA_INIT', 0.1),
        p39_arbiter=p39.get('ARBITER', False),
        p39_path_dropout_p=p39.get('PATH_DROPOUT_P', 0.25),
        p39_router_ce_w=p39.get('ROUTER_CE_W', 0.4),
        p391_vicreg=vic.get('ENABLE', False),
        p391_vicreg_lvar=vic.get('LVAR', 0.1),
        p391_vicreg_lcov=vic.get('LCOV', 0.01),
        p391_vicreg_tokens=vic.get('TOKENS', 2048),
        p391_vicreg_lidar_w=vic.get('LIDAR_W', 1.0),
        p391_vicreg_other_w=vic.get('OTHER_W', 0.25),
        p41_fcr=fcr.get('ENABLE', False),
        p41_fcr_lambda=fcr.get('LAMBDA', 0.1),
        p42_mask_img=p42.get('ENABLE', False),
        p42_mask_frac=p42.get('FRAC', 0.5),
        p42_mask_warmup_ep=p42.get('WARMUP_EP', 20),
        p43_m2f_head=p43.get('M2F_HEAD', False),
        # LATERAL is on by default WHEN P43 is on, and follows M2F_HEAD when
        # unset, so `P43: {M2F_HEAD: false}` alone means "P43 fully off = the
        # forward is byte-identical to the lineage baseline". Set LATERAL
        # explicitly to run either half on its own (lateral-only ablation arm).
        p43_lateral=p43.get('LATERAL', p43.get('M2F_HEAD', False)),
        p43_num_taps=p43.get('NUM_TAPS', 3),
        p43_num_queries=p43.get('NUM_QUERIES', 100),
        p43_dec_layers=p43.get('DEC_LAYERS', 6),
        p43_dim=p43.get('DIM', 256),
        p43_num_heads=p43.get('NUM_HEADS', 8),
        p43_mlp_ratio=p43.get('MLP_RATIO', 2.0),
        p43_w_cls=p43.get('W_CLS', 2.0),
        p43_w_bce=p43.get('W_BCE', 5.0),
        p43_w_dice=p43.get('W_DICE', 5.0),
        p43_no_obj_w=p43.get('NO_OBJ_W', 0.1),
        p43_num_points=p43.get('NUM_POINTS', 12544),
        p43_oversample=p43.get('OVERSAMPLE', 3.0),
        p43_importance=p43.get('IMPORTANCE', 0.75),
        p43_deep_supervision=p43.get('DEEP_SUPERVISION', True),
        p43_lambda=p43.get('LAMBDA', 1.0),
        p43_lambda_warmup_ep=p43.get('LAMBDA_WARMUP_EP', 5),
        p43_eval_head=p43.get('EVAL_HEAD', False),
        p43_sem_source=p43.get('SEM_SOURCE', 'pixel'),
        p43_thing_ids=p43.get('THING_IDS', None),
        taps_enable=taps.get('ENABLE', False),                      # [E1]
        taps_layers=tuple(taps.get('LAYERS', (6, 12, 18, 24))),     # [E1] 1-indexed 블록
        taps_mode=taps.get('MODE', 'per_modal'),                    # [E1] per_modal|mean
        p44_local_mask=p44_lm.get('ENABLE', False),
        p44_mask_mode=p44_lm.get('MODE', 'rect'),
        p44_mask_frac=p44_lm.get('FRAC', 0.5),
        p44_mask_warmup_ep=p44_lm.get('WARMUP_EP', 20),
        p44_area_ratio=tuple(p44_lm.get('AREA_RATIO', (0.1, 0.5))),
        p44_num_regions=tuple(p44_lm.get('NUM_REGIONS', (1, 3))),
        p44_coverage_dilate=p44_lm.get('COVERAGE_DILATE', 31),
        p44_blob_grid=p44_lm.get('BLOB_GRID', 16),
        p44_blob_p=p44_lm.get('BLOB_P', 0.5),
        p44_hard_pixel_aux=p44_hp.get('ENABLE', False),
        p44_hard_pixel_w=p44_hp.get('WEIGHT', 0.5),
        p44_validity_renorm=p44_vr.get('ENABLE', False),
        p44_validity_dilate=p44_vr.get('DILATE', 1),
        p44_mutual_kl=p44_mk.get('ENABLE', False),
        p44_mkl_w=p44_mk.get('WEIGHT', 0.5),
        p44_mkl_t=p44_mk.get('TEMPERATURE', 1.0),
        p44_mkl_warmup_ep=p44_mk.get('WARMUP_EP', 10),
        p44_rel_corr=p44_rc.get('ENABLE', False),
        p44_rc_w=p44_rc.get('WEIGHT', 0.1),
        p44_rc_pairs=p44_rc.get('PAIRS', 2048),
        p44_rc_mode=p44_rc.get('MODE', 'mse'),
        p44_rc_warmup_ep=p44_rc.get('WARMUP_EP', 10),
        p46_proto=p46_c3.get('ENABLE', False),
        # [E3] SRC(신규 명칭) 우선, 없으면 기존 FEATURE 키 — 기존 config byte-불변.
        p46_proto_dim_src=p46_c3.get('SRC', p46_c3.get('FEATURE', 'mfeat')),
        p46_proto_lambda=p46_c3.get('LAMBDA', 0.1),
        p46_proto_ema=p46_c3.get('EMA', 0.999),
        p46_proto_temp=p46_c3.get('TEMPERATURE', 0.1),
        p46_proto_pixels=p46_c3.get('PIXELS', 4096),
        p46_proto_warmup_ep=p46_c3.get('WARMUP_EP', 5),
        p46_proto_agree_lambda=p46_c3.get('AGREE_LAMBDA', 0.0),   # [E3]
        # [E4] 혼동 쌍 margin — WARMUP_EP 미지정 시 C3 proto warmup을 계승한다
        # (auto 쌍은 그 시점 = "bank가 채워진 뒤"에 확정하는 것이 맞다).
        p46_cm_enable=p46_cm.get('ENABLE', False),
        p46_cm_pairs=p46_cm.get('PAIRS', 'auto_val_k5'),
        p46_cm_margin=p46_cm.get('MARGIN', 0.5),
        p46_cm_lambda=p46_cm.get('LAMBDA', 0.05),
        p46_cm_val_images=p46_cm.get('VAL_IMAGES', 200),
        p46_cm_source=p46_cm.get('SOURCE', 'proto'),
        p46_cm_warmup_ep=p46_cm.get('WARMUP_EP', p46_c3.get('WARMUP_EP', 5)),
        p47_2_unibal=p47_2.get('ENABLE', False),
        p47_2_lambda_u=p47_2.get('LAMBDA_U', 0.4),
        p47_2_modals=p47_2.get('MODALS', 'all'),
        p47_2_head=p47_2.get('HEAD', 'linear'),
        p47_2_hidden=p47_2.get('HIDDEN', 256),
        p47_2_warmup_ep=p47_2.get('WARMUP_EP', 0),
        p47_2_gt_div=p47_2.get('GT_DIV', 4),
        p47_2_reduce=p47_2.get('REDUCE', 'mean'),
        p45_fogstyle=p45_fs.get('ENABLE', False),
        p45_prob=p45_fs.get('PROB', 0.5),
        p45_sigma=p45_fs.get('SIGMA', 0.5),
        p45_weight=p45_fs.get('WEIGHT', 0.1),
        p45_detach_clean=p45_fs.get('DETACH_CLEAN', True),
        rca_enable=rca.get('ENABLE', False),
        rca_p_max=rca.get('P_MAX', 0.5),
        rca_warmup_ep=rca.get('WARMUP_EP', 20),
        rca_quantile=rca.get('QUANTILE', 0.3),
        rca_alpha_min=rca.get('ALPHA_MIN', 0.1),
        rca_alpha_max=rca.get('ALPHA_MAX', 0.5),
        rca_readout_w=rca.get('READOUT_W', 0.5),
        rca_buf_size=rca.get('BUF_SIZE', 512),
        rca_min_fill=rca.get('MIN_FILL', 128),
        modal_dropout=mdrop.get('ENABLE', False),
        modal_dropout_p=mdrop.get('P', 0.3),
        modal_dropout_targets=tuple(tgt_idx) if tgt_idx else (0, 1),
        modal_dropout_warmup_ep=mdrop.get('WARMUP_EP', 20),
        cmlc_enable=cmlc.get('ENABLE', False),                              # [P51]
        cmlc_layers=tuple(cmlc.get('COUPLE_LAYERS', (6, 12, 18))),
        cmlc_rank=cmlc.get('RANK', 16),
        # [P52] adaptive — LAMBDA_MAX 미지정 시 현행 균일 λ(P46.C3_PROTO.LAMBDA)을
        # 계승해 상한이 기존 처방 강도를 넘지 않게 한다.
        c3_adaptive=c3a.get('ENABLE', False),
        c3_adaptive_lambda_max=c3a.get('LAMBDA_MAX', p46_c3.get('LAMBDA', 0.1)),
        c3_adaptive_tau=c3a.get('TAU', 0.25),
        c3_adaptive_momentum=c3a.get('EMA_M', 0.99),
        c3_adaptive_warmup_ep=c3a.get('WARMUP_EP', 5),
        unibal_adaptive=uba.get('ENABLE', False),
        unibal_adaptive_lambda_u_max=uba.get('LAMBDA_U_MAX', 0.4),
        unibal_adaptive_cap=uba.get('CAP', 2.0),
        unibal_adaptive_momentum=uba.get('EMA_M', 0.99),
        unibal_adaptive_warmup_ep=uba.get('WARMUP_EP', 0),
        unibal_adaptive_warmup_small=uba.get('WARMUP_SMALL', 0.05),
        # [DETAIL_BRANCH] 고해상도 세부 가지 (기본 OFF → 키 없으면 byte-동일)
        detail_enable=detail.get('ENABLE', False),
        detail_stem_dim=detail.get('STEM_DIM', 32),
        detail_levels=tuple(detail.get('LEVELS', (4, 8))),
        detail_mode=detail.get('MODE', 'shared_stem'),
        detail_gate_init=detail.get('GATE_INIT', 0.1),
        detail_input_norm=detail.get('INPUT_NORM', 'same'),
        detail_norm=detail.get('NORM', 'gn'),
        # [BOUNDARY_REFINE/R1] depth 에지-prior FPN 정제 (기본 OFF → 키 없으면 byte-동일)
        brefine_enable=brefine.get('ENABLE', False),
        brefine_levels=tuple(brefine.get('LEVELS', (4,))),
        brefine_k_init=brefine.get('K_INIT', 10.0),
        brefine_gamma_init=brefine.get('GAMMA_INIT', 0.1),
        # [HIRES_ADAPTER] 고해상 경로 (기본 OFF → 키 없으면 byte-동일)
        hires_enable=hires.get('ENABLE', False),
        hires_dim=hires.get('DIM', 512),
        hires_stem_dim=hires.get('STEM_DIM', 64),
        hires_mode=hires.get('MODE', 'shared_stem'),
        hires_n_heads=hires.get('N_HEADS', 8),
        hires_n_points=hires.get('N_POINTS', 4),
        hires_deform_ratio=hires.get('DEFORM_RATIO', 0.5),
        hires_cffn_ratio=hires.get('CFFN_RATIO', 0.25),
        hires_extra_extractors=hires.get('EXTRA_EXTRACTORS', 2),
        hires_modals=hires.get('MODALS', None),
        hires_sensor_select=hires.get('SENSOR_SELECT', 'none'),
        # [SGA] 구조 안내 어댑터 (기본 OFF → 키 없으면 byte-동일)
        sga_enable=sga.get('ENABLE', False),
        sga_guide=sga.get('GUIDE', 'side'),
        sga_pass=sga.get('PASS', 'offsets'),
        sga_placement=sga.get('PLACEMENT', 'inblock'),
        sga_dim=sga.get('DIM', 32),
        sga_struct_dim=sga.get('STRUCT_DIM', 128),
        sga_apply_modals=sga.get('APPLY_MODALS', None),
        sga_offset_head=sga.get('OFFSET_HEAD', 'shared'),
        sga_guide_weights=sga.get('GUIDE_WEIGHTS', False),
        sga_guide_contrast=sga.get('GUIDE_CONTRAST', False),
        sga_exchange=sga.get('EXCHANGE', 'none'),
        sga_res_gate=sga.get('RES_GATE', 'none'),
        sga_rel_head=sga.get('REL_HEAD', 'none'),
        sga_rel_sup_w=sga.get('REL_SUP_W', 0.0),
        sga_rel_target=sga.get('REL_TARGET', 'label'),
        sga_rel_tau=sga.get('REL_TAU', 0.3),
        sga_rel_input=sga.get('REL_INPUT', 'none'),
        sga_rel_detach=sga.get('REL_DETACH', True),
        sga_rel_self_bias=sga.get('REL_SELF_BIAS', 4.0),
        sga_rel_sharp=sga.get('REL_SHARP', 1.0),
        sga_restore_w=sga.get('RESTORE_W', 0.0),
        # [P54-QAF] 품질 인지 융합 (기본 OFF → 키 없으면 byte-동일)
        qaf_enable=qaf.get('ENABLE', False),
        qaf_mask_modals=qaf.get('MASK_MODALS', ['depth', 'lidar']),
        qaf_self_attn=qaf.get('SELF_ATTN', True),
        qaf_key_mask=qaf.get('KEY_MASK', True),
        qaf_weighted_mean=qaf.get('WEIGHTED_MEAN', True),
        qaf_head_hidden=qaf.get('HEAD_HIDDEN', 256),
        qaf_eps=qaf.get('EPS', 1.0e-4),
        qaf_detach_mask=qaf.get('DETACH_MASK', False),
        # [P55] 무감독 다중블록 모달 게이트 (기본 OFF → 키 없으면 byte-동일)
        p55_enable=p55.get('ENABLE', False),
        p55_fractions=tuple(p55.get('FRACTIONS', (0.1, 0.25, 0.5))),
        p55_hidden=p55.get('HIDDEN', 64),
        p55_r_floor=p55.get('R_FLOOR', 0.05),
        p55_init_bias=p55.get('INIT_BIAS', 3.0),
        p55_use_agreement=p55.get('USE_AGREEMENT', True),
        p55_mask_modals=p55.get('MASK_MODALS', None),
        p55_key_mask=p55.get('KEY_MASK', True),
        p55_weighted_mean=p55.get('WEIGHTED_MEAN', True),
        p55_self_attn=p55.get('SELF_ATTN', False),
        p55_var_w=p55.get('VAR_W', 0.0),
        p55_var_floor=p55.get('VAR_FLOOR', 0.05),
        # [P56-B] 거리 조건화 교차 attention (기본 OFF → 키 없으면 byte-동일)
        range_bias_enable=rbias.get('ENABLE', False),
        range_bias_source=tuple(rbias.get('SOURCE', ('depth', 'lidar'))),
        range_bias_log_space=rbias.get('LOG_SPACE', True),
        range_bias_init_lambda=rbias.get('INIT_LAMBDA', 0.0),
        range_bias_init_sigma=rbias.get('INIT_SIGMA', 1.0),
        range_bias_per_head=rbias.get('PER_HEAD', True),
        range_bias_eps=rbias.get('EPS', 1e-3),
        # [DRN-261222-02] 희소 센서 주입 (기본 OFF → ENABLE 참일 때만 dict 전달,
        # 아니면 None → 모듈 미생성·byte-동일)
        sparse_inject=(sinj if sinj.get('ENABLE', False) else None),
        # [DRN-261228-02] SPARSE_SPLAT (기본 OFF → ENABLE 참일 때만 dict, 아니면 None
        # → 모듈 미생성·byte-동일)
        sparse_splat=(ssp if ssp.get('ENABLE', False) else None),
        # [DRN-261229-01] DEPTH_TOKENS (기본 OFF → None → 모듈 미생성·byte-동일)
        depth_tokens=(dtk if dtk.get('ENABLE', False) else None),
    )
