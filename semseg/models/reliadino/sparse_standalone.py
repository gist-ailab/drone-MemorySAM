"""[DRN-261225-01] 희소 센서 전용 인코더를 **따로** 학습해 보는 단독 모델.

4센서 모델에 붙이기 전에, 전용 인코더가 (1) 직접 감독으로 붕괴 없이 배우는지,
(2) 어떤 구조·초기값이 좋은지를 4센서 학습 없이 재는 진단용 모델이다. 주 백본
(동결 DINOv3 ViT-L)은 전혀 쓰지 않는다 — 희소 인코더 + 가벼운 머리만 둔다.

팔(arm):
  A       : 지금 인코더(`sparse_inject._SparseEncoder`, stride 16) + 토큰별 2층 머리.
            인코더 + 머리를 함께 학습한다.
  A_rand  : A 와 같되 인코더를 무작위로 **고정**(requires_grad=False, 항상 eval).
            머리만 학습된다 — 무작위 특징 위 머리만의 점수(대조).
  B       : ConvNeXt-T 앞 3단(1/4·1/8·1/16, 무작위 초기화) + 다중 해상도 머리.
  C       : B 와 같되 DINOv3 사전학습 ConvNeXt-T 가중치. 만든 직후 지문을 확인해
            사전학습이 실제로 읽혔을 때만 통과한다(아니면 RuntimeError).

`forward(x)` 는 x=(B,3,H,W)(H·W 는 16 의 배수)를 받아 dict 를 돌려준다:
  logits  (B,19,H/4,W/4)
  feat    읽기용 특징(팔마다 채널·격자가 다르다). A=256채널 1/16 격자(= feat16 과
          같은 텐서), B/C=128채널 1/4 격자.
  feat16  (B,C16,H/16,W/16) — A=256, B/C=384(셋째 단 출력)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from semseg.models.reliadino.sparse_inject import _SparseEncoder


# arm C 지문(DINOv3 사전학습 ConvNeXt-T). float64 절댓값 합. 무작위 초기화면 약 74·299.
_C_FINGERPRINT = {
    'stem_0.weight': 32.4508,
    'stages_2.blocks.8.conv_dw.weight': 94.5314,
}
_C_FP_RTOL = 1e-3


class _ChannelLastHead(nn.Module):
    """토큰별(화소별) 2층 머리. 채널 마지막으로 LN→Linear→GELU→Linear 를 적용한다."""

    def __init__(self, dim: int, hidden: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x (B,C,h,w) → (B,h,w,C) → 머리 → (B,num_classes,h,w)
        y = self.net(x.permute(0, 2, 3, 1))
        return y.permute(0, 3, 1, 2)


class StandaloneSparseSeg(nn.Module):
    """단독 학습용 희소 센서 분할 모델. arm ∈ {A, A_rand, B, C}."""

    ARMS = ('A', 'A_rand', 'B', 'C')

    def __init__(self, arm: str = 'A', num_classes: int = 19, drop_path: float = 0.1):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(f"arm 은 {self.ARMS} 중 하나여야 한다 (got {arm!r}).")
        self.arm = arm
        self.num_classes = int(num_classes)

        if arm in ('A', 'A_rand'):
            self.enc = _SparseEncoder(32, 256)
            self.head = _ChannelLastHead(256, 256, self.num_classes)
            if arm == 'A_rand':
                for p in self.enc.parameters():
                    p.requires_grad = False
        else:
            self.enc = self._make_convnext(arm, drop_path)
            # 세 단 채널 96·192·384 → 각 128 로 사영 후 1/4 격자에서 이어 붙임.
            self.lat = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in (96, 192, 384)])
            self.fuse = nn.Sequential(nn.Conv2d(384, 128, 1), nn.GELU())
            self.cls = nn.Conv2d(128, self.num_classes, 1)

    @staticmethod
    def _make_convnext(arm: str, drop_path: float) -> nn.Module:
        import timm
        pretrained = (arm == 'C')
        name = 'convnext_tiny.dinov3_lvd1689m' if arm == 'C' else 'convnext_tiny'
        model = timm.create_model(
            name, pretrained=pretrained, features_only=True,
            out_indices=(0, 1, 2), drop_path_rate=drop_path)
        if arm == 'C':
            StandaloneSparseSeg._check_fingerprint(model)
        return model

    @staticmethod
    def _check_fingerprint(model: nn.Module) -> None:
        """arm C: 사전학습 가중치가 실제로 읽혔는지 지문으로 확인한다(아니면 RuntimeError)."""
        sd = model.state_dict()
        for key, want in _C_FINGERPRINT.items():
            got = None
            for k, v in sd.items():
                if k.endswith(key):
                    got = float(v.double().abs().sum())
                    break
            if got is None:
                raise RuntimeError(f"[PRETRAINED] convnext 지문 키 '{key}' 를 찾지 못했다.")
            if abs(got - want) > _C_FP_RTOL * want:
                raise RuntimeError(
                    f"[PRETRAINED] convnext_tiny.dinov3_lvd1689m 지문 불일치: "
                    f"'{key}' abs-sum={got:.4f}, 기대={want} (무작위 초기화면 약 74·299). "
                    "사전학습 가중치가 읽히지 않았다 — 학습을 멈춘다.")
        print('[PRETRAINED] convnext_tiny.dinov3_lvd1689m fingerprint OK', flush=True)

    # ── forward ──────────────────────────────────────────────────────────────
    def train(self, mode: bool = True):
        super().train(mode)
        # A_rand 의 인코더는 무작위로 고정 — train() 을 불러도 eval 로 유지한다.
        if self.arm == 'A_rand':
            self.enc.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict:
        B, _, H, W = x.shape
        if H % 16 or W % 16:
            raise ValueError(f"H·W 는 16 의 배수여야 한다 (got {H}×{W}).")
        if self.arm in ('A', 'A_rand'):
            # SparseSensorInjector.encode 와 같은 방식 — 나눗셈을 float32 로 한다.
            with torch.autocast(device_type=x.device.type, enabled=False):
                T = self.enc(x.float(), (H // 16, W // 16))       # (B,256,H/16,W/16)
            logits16 = self.head(T)                               # (B,19,H/16,W/16)
            logits = F.interpolate(logits16, size=(H // 4, W // 4),
                                   mode='bilinear', align_corners=False)
            return {'logits': logits, 'feat': T, 'feat16': T}

        feats = self.enc(x)                                       # [96@1/4, 192@1/8, 384@1/16]
        ups = []
        for conv, f in zip(self.lat, feats):
            u = conv(f)
            if u.shape[-2:] != (H // 4, W // 4):
                u = F.interpolate(u, size=(H // 4, W // 4),
                                  mode='bilinear', align_corners=False)
            ups.append(u)
        cat = torch.cat(ups, 1)                                   # (B,384,H/4,W/4)
        feat = self.fuse(cat)                                     # (B,128,H/4,W/4)
        logits = self.cls(feat)                                   # (B,19,H/4,W/4)
        return {'logits': logits, 'feat': feat, 'feat16': feats[2]}

    def param_counts(self) -> dict:
        enc = sum(p.numel() for p in self.enc.parameters())
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable,
                'encoder': enc, 'head': total - enc}
