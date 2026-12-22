#!/usr/bin/env python3
"""[SGA] 구조 안내 어댑터 스모크 — CPU, 사전학습 가중치 없이, 3분 이내.

작은 timm ViT 로 FrozenViTEncoder 를 만들고(사전학습 없음, 입력 128×128, 탭 4개),
SpatialPrior(hires.spm 역할)와 StructureGuidedAdapter 를 묶어 ReliaDINO._encode_all 과
같은 순서로 돌리는 조립 함수(`run_encoder`)로 아래를 모두 assert 한 뒤 'ALL PASS' 를
출력한다. smoke_hires_sensor_select.py 의 방식을 따른다.

가정(ambiguity resolved):
  - 항목 5(gradient): 'U 에 임의 값을 넣은 뒤'는 0 초기화 잔차 경로를 활성화하라는 뜻으로
    읽어, offsets 모드에서는 안내 경로도 살아나도록 P 도 함께 임의화한다(P=0 이면 offset·
    mask 가 S 에 의존하지 않아 stem/sel/접기 conv 로 grad 가 흐르지 않는다). 그래야 'side
    에서 stem·sel·접기 conv grad≠0' 이 성립한다.
  - stem 입력은 백본 입력과 같은 텐서를 쓴다(_encode_all 규약).

실행:
    CUDA_VISIBLE_DEVICES="" /home/jemo/anaconda3/envs/MMSS_SAM/bin/python tools/smoke_sga.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semseg.models.reliadino.encoder import FrozenViTEncoder          # noqa: E402
from semseg.models.reliadino.hires_adapter import SpatialPrior, HiResAdapter  # noqa: E402
from semseg.models.reliadino.sga import StructureGuidedAdapter        # noqa: E402
from semseg.models.reliadino.model import (  # noqa: E402
    _sga_rel_target, _sga_rel_target_featdist, _sga_rel_target_hybrid)
from semseg.datasets.degrade import OP_NAMES  # noqa: E402

TAPS = [3, 6, 9, 12]       # 1-indexed → 4 탭
HDIM = 8                   # stem(hires) 레벨 투영 차원
SGA_DIM = 8                # 병목 차원 d_b
SGA_SDIM = 16              # 구조 특징 차원


def make_encoder(backbone='vit_tiny_patch16_224', fallback='', img_size=128, n=4, seed=0):
    torch.manual_seed(seed)
    return FrozenViTEncoder(
        backbone=backbone, fallback=fallback, pretrained=False, img_size=img_size,
        num_modalities=n, lora_r=2, tap_layers=list(TAPS))


def make_spm(n, seed=1):
    torch.manual_seed(seed)
    return SpatialPrior(dim=HDIM, stem_dim=8, mode='shared_stem', num_modalities=n,
                        norm='gn', modal_indices=tuple(range(n)), sensor_select=False)


def make_sga(n, guide, pass_mode, embed_dim, seed=2, apply_indices=None,
             offset_head='shared', guide_weights=False, guide_contrast=False,
             exchange='none', res_gate='none', rel_head='none', rel_detach=True,
             rel_input='none'):
    torch.manual_seed(seed)
    return StructureGuidedAdapter(
        num_modalities=n, embed_dim=embed_dim, bottleneck_dim=SGA_DIM,
        struct_dim=SGA_SDIM, guide=guide, pass_mode=pass_mode, hires_dim=HDIM,
        modal_indices=tuple(range(n)), apply_indices=apply_indices,
        offset_head=offset_head, guide_weights=guide_weights,
        guide_contrast=guide_contrast, exchange=exchange, res_gate=res_gate,
        rel_head=rel_head, rel_detach=rel_detach, rel_input=rel_input)


def test_rel_targets():
    labels = {'presence': torch.tensor([[0., 1., 1., 1.]]),
              'severity': torch.tensor([[1., 0., 0.8, 0.5]]),
              'op': torch.tensor([[1, 0, OP_NAMES.index('patch_drop'), OP_NAMES.index('gaussian_blur')]]),
              'mask16': torch.ones(1, 4, 2, 2)}
    t = _sga_rel_target(labels, (0, 1, 2, 3), (4, 4))
    assert t.shape == (1, 4, 4, 4, 4)
    assert torch.all(t[:, 0] == 0) and torch.all(t[:, 1] == 1)
    assert torch.all(t[:, 2] == 0) and torch.allclose(t[:, 3], torch.full_like(t[:, 3], 0.5))
    labels['mask16'][0, 2, 0, 0] = 0
    t = _sga_rel_target(labels, (2,), (4, 4))
    assert torch.all(t[0, 0, :, :2, :2] == 1)
    src = [[torch.ones(1, 2, 2, 2) for _ in range(4)] for _ in range(2)]
    clean = [[-torch.ones(1, 2, 2, 2) for _ in range(4)], None]
    ft = _sga_rel_target_featdist(src, clean, (0, 1), 0.3)
    assert torch.allclose(ft[:, 0], torch.full_like(ft[:, 0], torch.exp(torch.tensor(-2/0.3))))
    assert torch.all(ft[:, 1] == 1)
    clean[0] = src[0]
    assert torch.allclose(_sga_rel_target_featdist(src, clean, (0, 1), 0.3),
                          torch.ones_like(ft), atol=1e-6)
    print('  [PASS] 신뢰도 label·featdist 목표: 결측/구조/광학/보간/동일/반대')


def test_rel_hybrid_target():
    indices = tuple(range(6))
    src = [[torch.ones(1, 2, 4, 4, requires_grad=True) for _ in range(4)]
           for _ in indices]
    clean = [[-torch.ones(1, 2, 4, 4) for _ in range(4)] for _ in range(5)] + [None]
    # 진폭 절반 손상은 featdist=1로 두어 변화율 0.5 상한을 직접 검사한다.
    clean[3] = [torch.ones(1, 2, 4, 4) for _ in range(4)]
    labels = {'presence': torch.tensor([[0., 1., 1., 1., 1., 1.]]),
              'op': torch.tensor([[1, OP_NAMES.index('patch_drop'),
                                   OP_NAMES.index('lidar_beamdrop'),
                                   OP_NAMES.index('depth_hole'),
                                   OP_NAMES.index('gaussian_blur'), 0]])}
    raw_clean = [torch.ones(1, 3, 8, 8) for _ in indices]
    raw_clean[2][:, :, :, :4] = 0  # 원래 비어 있던 영역
    raw = [v.clone() for v in raw_clean]
    raw[0].zero_()
    raw[1][:, :, :, :4] = 0
    raw[3][:, :, :, :4] *= 0.5
    feat = _sga_rel_target_featdist(src, clean, indices, 0.3, labels)
    hybrid = _sga_rel_target_hybrid(src, clean, indices, 0.3, labels,
                                    (4, 4), raw, raw_clean, 2)
    assert hybrid.shape == (1, 6, 4, 4, 4) and not hybrid.requires_grad
    assert torch.all(hybrid[:, 0] == 0)
    assert torch.all(hybrid[:, 1, :, :, :2] == 0)
    assert torch.equal(hybrid[:, 1, :, :, 2:], feat[:, 1, :, :, 2:])
    assert torch.equal(hybrid[:, 2], feat[:, 2])
    assert torch.allclose(hybrid[:, 3, :, :, :2], torch.full_like(hybrid[:, 3, :, :, :2], 0.5))
    assert torch.equal(hybrid[:, 3, :, :, 2:], feat[:, 3, :, :, 2:])
    assert torch.equal(hybrid[:, 4], feat[:, 4])
    assert torch.all(hybrid[:, 5] == 1)
    assert torch.equal(_sga_rel_target_hybrid(src, clean, indices, 0.3, labels,
                                               (4, 4), raw, None, 2), feat.where(
                                                   labels['presence'][:, :, None, None, None] > 0.5,
                                                   torch.zeros_like(feat)))
    missing_clean = list(raw_clean)
    missing_clean[1] = None
    without_clean = _sga_rel_target_hybrid(src, clean, indices, 0.3, labels,
                                            (4, 4), raw, missing_clean, 2)
    assert torch.equal(without_clean[:, 1], feat[:, 1])
    print('  [PASS] hybrid 목표: 결측·실제 변화율·원래 빈 곳·진폭 절반·광학·정상')


def test_rel_raw_input():
    zero = torch.zeros(1, 3, 32, 32, requires_grad=True)
    stats = StructureGuidedAdapter._raw_stats(zero, (2, 2), 16)
    assert stats.shape == (1, 4, 2, 2) and stats.dtype == torch.float32
    assert not stats.requires_grad and torch.all(stats == 0)
    half = torch.zeros(1, 3, 32, 32)
    half[:, :, :, 16:] = 1
    half.requires_grad_()
    stats = StructureGuidedAdapter._raw_stats(half, (2, 2), 16)
    assert stats.shape == (1, 4, 2, 2) and not stats.requires_grad
    assert torch.all(stats[:, :3, :, 0] == 0)
    assert torch.all(stats[:, 3] == 1)
    assert torch.allclose(stats[:, 0, :, 1], torch.ones_like(stats[:, 0, :, 1]))
    assert StructureGuidedAdapter._raw_stats(half, (1, 1), 16).shape == (1, 4, 1, 1)
    base = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor', rel_head='private')
    explicit_none = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                             rel_head='private', rel_input='none')
    assert base.state_dict().keys() == explicit_none.state_dict().keys()
    assert not hasattr(base, 'Rraw') and not hasattr(explicit_none, 'Rraw')
    assert all(torch.equal(v, explicit_none.state_dict()[k])
               for k, v in base.state_dict().items())
    same_pj = _xg_guidance(2)['pj']
    assert torch.equal(base.reliability({'pj': same_pj, 'cache': {}}, (8, 8)),
                       explicit_none.reliability({'pj': same_pj, 'cache': {}}, (8, 8)))
    raw = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                   rel_head='private', rel_input='raw')
    assert all(raw.R[s][0].in_channels == base.R[s][0].in_channels for s in range(2))
    assert len(raw.Rraw) == 2 and all(raw.Rraw[s][0].in_channels == 4 for s in range(2))
    assert all(torch.all(raw.Rraw[s][2].bias == 0) for s in range(2))
    partial = make_sga(3, 'side', 'offsets', 16, offset_head='per_sensor',
                       rel_head='private', rel_input='raw', apply_indices=(0, 2))
    assert len(partial.Rraw[1]) == 0
    guide = _xg_guidance(2)
    guide.update(raw=[half, zero], patch=16)
    raw.reliability(guide, (8, 8))
    assert set(guide['cache']['raw_stats']) == {0, 1}
    assert not guide['cache']['raw_stats'][0].requires_grad
    try:
        make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor', rel_input='raw')
    except ValueError as exc:
        assert 'REL_HEAD' in str(exc)
    else:
        raise AssertionError('REL_INPUT=raw + REL_HEAD=none 허용')
    print('  [PASS] raw 입력: 4채널·전역 존재·별도 가지·캐시·머리 필수')


def test_rel_default_equivalence():
    a = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor')
    b = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                 rel_head='none', rel_detach=True)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    X = torch.randn(1, 16, 8, 8)
    assert torch.equal(a.apply(X, 0, 0, _xg_guidance(2)),
                       b.apply(X, 0, 0, _xg_guidance(2)))
    s = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                 exchange='reliability', rel_head='private')
    assert all(head.out_channels == 27 for per in s.P for head in per)
    assert not hasattr(s, 'xchg_gain')
    X0 = s.apply(X, 0, 0, _xg_guidance(2))
    assert torch.equal(X0, X)
    print('  [PASS] 신뢰도 기본값 불변: state_dict 키·값·출력, 새 교환 P=27·초기 잔차 0')


def test_rel_head_and_options():
    kwargs = dict(offset_head='per_sensor', rel_head='private')
    sga = make_sga(2, 'side', 'offsets', 16, **kwargs)
    guide = _xg_guidance(2)
    rho = sga.reliability(guide, (8, 8))
    assert rho.shape == (1, 2, 4, 8, 8) and torch.all(rho == 2)
    rho.sum().backward()
    assert all(p.grad is None for p in sga.fold.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in sga.R.parameters())
    partial = make_sga(3, 'side', 'offsets', 16, offset_head='per_sensor',
                       rel_head='private', apply_indices=(2, 0))
    assert partial.apply_indices == (0, 2) and len(partial.R[1]) == 0
    with torch.no_grad():
        partial.R[0][2].bias.fill_(1)
        partial.R[2][2].bias.fill_(3)
    ordered = partial.reliability(_xg_guidance(3), (8, 8))
    assert torch.all(ordered[:, 0] == 1) and torch.all(ordered[:, 1] == 3)
    for opts in ({'exchange': 'reliability'}, {'res_gate': 'reliability'}):
        try:
            make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor', **opts)
            raise AssertionError('REL_HEAD 누락 허용')
        except ValueError:
            pass
    try:
        make_sga(1, 'side', 'offsets', 16, **kwargs)
        raise AssertionError('적용 센서 1개 허용')
    except ValueError:
        pass
    print('  [PASS] 신뢰도 머리: 초기 2.0·순서·입력 detach·옵션 오류')


def test_rel_exchange_gate():
    sga = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                   exchange='reliability', res_gate='reliability', rel_head='private').eval()
    sga.stash_guidance = True
    X = torch.randn(1, 16, 8, 8)
    guide = _xg_guidance(2)
    with torch.no_grad():
        for sensor in range(2):
            sga.apply(X, sensor, 0, guide)
    w = sga._last_mixw[(0, 0)]
    assert torch.allclose(w.sum(1), torch.ones_like(w[:, 0]))
    expected = torch.exp(torch.tensor(4.))/(torch.exp(torch.tensor(4.))+1)
    assert torch.allclose(w[:, 0].mean(), expected, atol=1e-5)
    assert torch.allclose(sum(sga._last_gate[(i, 0)] for i in range(2)), torch.full_like(sga._last_gate[(0, 0)], 2.0))
    sga._gate_off = True
    sga._reset_stash()
    with torch.no_grad():
        sga.apply(X, 0, 0, _xg_guidance(2))
    assert torch.all(sga._last_gate[(0, 0)] == 1)
    sga._rel_mode = 'oracle'; sga._rel_oracle_missing = frozenset({1})
    sga._gate_off = False
    sga._reset_stash()
    with torch.no_grad():
        for sensor in range(2):
            sga.apply(X, sensor, 0, _xg_guidance(2))
    assert torch.all(sga._last_rel[:, 1] == -6)
    assert all((sga._last_mixw[(i, 0)][:, 1] < 1e-3).all() for i in range(2))
    sga._rel_mode = 'uniform'; sga._reset_stash()
    with torch.no_grad():
        sga.apply(X, 0, 0, _xg_guidance(2))
    assert torch.all(sga._last_rel == 0)
    sga.train(); sga._reset_stash()
    sga.apply(X, 0, 0, _xg_guidance(2))
    assert sga._last_rel is None and sga._last_mixw is None
    print('  [PASS] 신뢰도 혼합·게이트: 축 합·초기 자기 무게·oracle/uniform·stash')


def test_rel_grad_restore_autocast():
    def setup(detach):
        s = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                     exchange='reliability', rel_head='private', rel_detach=detach)
        randomize_U(s)
        with torch.no_grad():
            for sensor in range(2):
                s.R[sensor][2].weight.normal_(std=0.1)
                s.R[sensor][2].bias[sensor].add_(1)
        return s
    for detach in (True, False):
        s = setup(detach)
        guide = _xg_guidance(2)
        X = torch.randn(1, 16, 8, 8)
        task = sum(s.apply(X, i, k, guide).square().mean()
                   for i in range(2) for k in range(4))
        task.backward()
        r_grad = sum(float(p.grad.abs().sum()) for p in s.R.parameters() if p.grad is not None)
        assert (r_grad == 0) if detach else (r_grad > 0)
        for name in ('rel_self_bias', 'rel_sharp'):
            assert _nonzero_grad(getattr(s, name)), name
        assert _nonzero_grad(s.W[0]) and _nonzero_grad(s.up[0][0][2].weight)
        assert _nonzero_grad(s.down[0][0][1].weight)
        if detach:
            s.zero_grad(set_to_none=True)
            guide = _xg_guidance(2)
            F.binary_cross_entropy_with_logits(s.reliability(guide, (8, 8)),
                                               torch.zeros(1, 2, 4, 8, 8)).backward()
            assert any(_nonzero_grad(p) for p in s.R.parameters())
    s = setup(True)
    s.restore = True
    guide = _xg_guidance(2)
    target = torch.randn(1, 16, 8, 8, requires_grad=True)
    guide['clean'] = [[target.detach() for _ in range(4)], None]
    guide['rel_target'] = torch.zeros(1, 2, 4, 8, 8)
    out = s.apply(torch.randn(1, 16, 8, 8), 0, 0, guide)
    assert len(guide['cache']['restore']) == 1
    guide['cache']['restore'][0].backward()
    assert target.grad is None and _nonzero_grad(s.up[0][0][2].weight)
    assert _nonzero_grad(s.down[0][0][1].weight) and _nonzero_grad(s.W[0])
    guide = _xg_guidance(2)
    guide['clean'] = [[target.detach() for _ in range(4)], None]
    guide['rel_target'] = torch.ones(1, 2, 4, 8, 8)
    s.apply(torch.randn(1, 16, 8, 8), 0, 0, guide)
    assert 'restore' not in guide['cache']
    s.eval()
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        out = s.apply(torch.randn(1, 16, 8, 8), 0, 0, _xg_guidance(2))
    assert torch.isfinite(out.float()).all()
    print('  [PASS] 신뢰도 gradient·복원: detach 분리·R/BCE·down/up/W·마스크·bf16')


def test_guided_route_oracle():
    s = make_sga(3, 'side', 'offsets', 16, offset_head='per_sensor', exchange='guided').eval()
    s.stash_guidance = True
    s._route_oracle_missing = frozenset({1})
    X = torch.randn(1, 16, 8, 8)
    with torch.no_grad():
        s.apply(X, 0, 0, _xg_guidance(3))
        a, _ = s._last_route[(0, 0)]
        assert torch.all(a[:, 0] == 0) and torch.allclose(a[:, 1], torch.ones_like(a[:, 1]))
        s.apply(X, 1, 0, _xg_guidance(3))
        _, borrow = s._last_route[(1, 0)]
        assert torch.all(borrow == 2)
    print('  [PASS] guided 출처 oracle: 결측 출처 0·재정규화·결측 수신 borrow 2')


def test_rel_model_integration():
    from tools.smoke_hires_adapter import _base_cfg, _hires_block, _taps_block
    from semseg.models.reliadino.model import build_reliadino
    cfg = _base_cfg(64)
    cfg['DATASET']['MODALS'] = ['img', 'depth']
    m = cfg['MODEL']
    m['HIRES_ADAPTER'] = _hires_block()
    m['TAPS'] = _taps_block()
    m['SGA'] = {'ENABLE': True, 'OFFSET_HEAD': 'per_sensor',
                'REL_HEAD': 'private', 'REL_SUP_W': 0.2,
                'REL_TARGET': 'featdist', 'EXCHANGE': 'reliability',
                'RESTORE_W': 0.1, 'STRUCT_DIM': 16, 'DIM': 8}
    net = build_reliadino(cfg, 6).train()
    assert net._sga_needs_clean
    clean = [torch.randn(1, 3, 64, 64) for _ in range(2)]
    x = [clean[0].clone(), torch.zeros_like(clean[1])]
    labels = {'presence': torch.tensor([[1., 0.]]),
              'severity': torch.tensor([[0., 1.]]),
              'op': torch.tensor([[0, 1]]),
              'mask16': torch.ones(1, 2, 4, 4)}
    gt = torch.zeros(1, 64, 64, dtype=torch.long)
    _, _, aux = net(x, True, gt_mask=gt, qaf_labels=labels, sga_clean=clean)
    assert 'sga_rel' in aux and 'sga_restore' in aux
    (aux['sga_rel'] + aux['sga_restore']).backward()
    assert _nonzero_grad(net.encoder.sga.R[0][2].bias)
    assert net.encoder.sga._rel_train is None
    print('  [PASS] 모델 단일 패스: featdist·깨끗한 사전 패스·BCE/복원 aux·backward')


def test_rel_hybrid_raw_model_integration():
    import importlib
    from unittest.mock import patch
    from tools.smoke_hires_adapter import _base_cfg, _hires_block, _taps_block
    from semseg.models.reliadino.model import build_reliadino
    cfg = _base_cfg(64)
    cfg['DATASET']['MODALS'] = ['img', 'depth']
    m = cfg['MODEL']
    m['HIRES_ADAPTER'] = _hires_block()
    m['TAPS'] = _taps_block()
    m['SGA'] = {'ENABLE': True, 'OFFSET_HEAD': 'per_sensor',
                'REL_HEAD': 'private', 'REL_SUP_W': 0.2,
                'REL_TARGET': 'hybrid', 'REL_INPUT': 'raw',
                'EXCHANGE': 'reliability', 'RESTORE_W': 0.1,
                'STRUCT_DIM': 16, 'DIM': 8}
    net = build_reliadino(cfg, 6).train()
    assert net._sga_needs_clean
    clean = [torch.randn(1, 3, 64, 64) for _ in range(2)]
    x = [clean[0].clone(), torch.zeros_like(clean[1])]
    labels = {'presence': torch.tensor([[1., 0.]]),
              'severity': torch.tensor([[0., 1.]]),
              'op': torch.tensor([[0, 1]]),
              'mask16': torch.ones(1, 2, 4, 4)}
    captured = []
    rel_model = importlib.import_module('semseg.models.reliadino.model')
    original = rel_model._sga_rel_target_hybrid

    def record_target(*args):
        target = original(*args)
        captured.append(target.detach().clone())
        return target

    gt = torch.zeros(1, 64, 64, dtype=torch.long)
    with patch.object(rel_model, '_sga_rel_target_hybrid', side_effect=record_target):
        _, _, aux = net(x, True, gt_mask=gt, qaf_labels=labels, sga_clean=clean)
    assert len(captured) == 1 and torch.all(captured[0][:, 1] == 0)
    assert 'sga_rel' in aux and torch.isfinite(aux['sga_rel'])
    assert 'sga_restore' in aux and torch.isfinite(aux['sga_restore'])
    (aux['sga_rel'] + aux['sga_restore']).backward()
    assert _nonzero_grad(net.encoder.sga.R[0][2].bias)
    assert any(_nonzero_grad(p) for p in net.encoder.sga.Rraw.parameters())
    from semseg.optimizers import get_optimizer
    optimizer = get_optimizer(net, 'adamw', 1e-4)
    optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert all(id(p) in optimized for p in net.encoder.sga.R.parameters())
    assert all(id(p) in optimized for p in net.encoder.sga.Rraw.parameters())
    print('  [PASS] 모델 통합: hybrid·raw·reliability·복원·결측 목표 0·backward')


def test_rel_model_option_errors():
    from tools.smoke_hires_adapter import _base_cfg, _hires_block, _taps_block
    from semseg.models.reliadino.model import build_reliadino
    base = _base_cfg(64)
    base['DATASET']['MODALS'] = ['img', 'depth']
    base['MODEL']['HIRES_ADAPTER'] = _hires_block()
    base['MODEL']['TAPS'] = _taps_block()
    cases = [
        {'EXCHANGE': 'reliability'}, {'RES_GATE': 'reliability'},
        {'REL_SUP_W': 0.1}, {'RESTORE_W': 0.1, 'EXCHANGE': 'guided'},
        {'REL_HEAD': 'private', 'OFFSET_HEAD': 'shared'},
        {'REL_HEAD': 'private', 'EXCHANGE': 'none', 'RESTORE_W': 0.1},
        {'REL_HEAD': 'private', 'REL_TARGET': 'featdist', 'REL_SUP_W': 0.1},
        {'REL_HEAD': 'private', 'REL_TARGET': 'featdist', 'EXCHANGE': 'guided'},
        {'REL_INPUT': 'raw'},
    ]
    for options in cases:
        cfg = {'MODEL': dict(base['MODEL']), 'DATASET': base['DATASET'], 'TRAIN': base['TRAIN']}
        cfg['MODEL']['SGA'] = {'ENABLE': True, 'OFFSET_HEAD': 'per_sensor',
                               'STRUCT_DIM': 16, 'DIM': 8, **options}
        try:
            build_reliadino(cfg, 6)
        except ValueError as exc:
            assert '[SGA]' in str(exc), (options, exc)
        else:
            raise AssertionError(f'옵션 오류를 허용했다: {options}')
    print('  [PASS] 모델 옵션 오류: 머리·복원·featdist·구조 선행 조건')


def inputs(n, S=128, seed=1234):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, 3, S, S, generator=g) for _ in range(n)]


def run_encoder(encoder, spm, xs, uses_stem, capture_taps=True):
    """_encode_all 과 같은 순서: stem 안내 1회 → 센서 루프. (outs, taps) 반환."""
    sga = encoder.sga
    if sga is not None:
        if uses_stem:
            _levels, pj = spm.forward_with_per_sensor(xs)
            encoder.set_sga_guidance({'pj': pj, 'cache': {}})
        else:
            encoder.set_sga_guidance({'pj': None, 'cache': {}})
        if sga.exchange != 'none':
            saved_skip, saved_collect = encoder._sga_skip_point, encoder.collect_taps
            with torch.no_grad():
                encoder._sga_skip_point = frozenset(range(len(encoder.tap_layers)))
                encoder.collect_taps = True
                try:
                    src = []
                    for i in range(len(xs)):
                        if sga.applies_to(i):
                            encoder(xs[i], i)
                            src.append([t.detach() for t in encoder.last_taps])
                        else:
                            src.append(None)
                finally:
                    encoder._sga_skip_point, encoder.collect_taps = saved_skip, saved_collect
            encoder._sga_guidance['src'] = src
    outs, taps = [], []
    for i in range(len(xs)):
        outs.append(encoder(xs[i], i))
        taps.append([t.clone() for t in encoder.last_taps]
                    if (capture_taps and encoder.last_taps) else None)
    if sga is not None:
        encoder.set_sga_guidance(None)
    return outs, taps


def maxabs(a, b):
    return max((u - v).abs().max().item() for u, v in zip(a, b))


def taps_maxabs(ta, tb):
    return max(maxabs(ua, ub) for ua, ub in zip(ta, tb))


def randomize_U(sga):
    with torch.no_grad():
        for per_sensor in sga.up:
            if len(per_sensor) == 0:
                continue                      # 걸지 않는 센서의 빈 자리는 건너뛴다
            for seq in per_sensor:
                seq[2].weight.normal_()
                seq[2].bias.normal_()


def randomize_P(sga):
    if sga.P is None:
        return
    with torch.no_grad():
        for conv in sga.P:
            conv.weight.normal_(std=0.1)
            conv.bias.normal_(std=0.1)


COMBOS = [('side', 'offsets'), ('self', 'offsets'),
          ('side_private', 'offsets'), ('side', 'values')]
PLACEMENTS = ['inblock', 'taps']


def test_off_equivalence():
    enc = make_encoder(n=2)
    spm = make_spm(2)
    xs = inputs(2)
    enc.eval()
    with torch.no_grad():
        outs, taps = run_encoder(enc, spm, xs, uses_stem=False)
        # 같은 가중치의 backbone.forward_features 와 직접 대조.
        for i, o in enumerate(outs):
            tok = enc.backbone.forward_features(xs[i])
            tok = tok[:, enc.num_prefix_tokens:]
            B, N, C = tok.shape
            h = w = xs[i].shape[-1] // enc.patch
            ref = tok.transpose(1, 2).reshape(B, C, h, w)
            assert torch.allclose(o, ref, atol=1e-6), \
                f"off: 센서 {i} 출력이 forward_features 재구성과 다르다"
        assert all(t is not None and len(t) == 4 for t in taps), "off: last_taps 4개가 아니다"
    print("  [PASS] off 등가: SGA 미설정 출력 = backbone.forward_features 재구성, 탭 4개")


def test_enabled_equivalence():
    enc = make_encoder(n=2)
    spm = make_spm(2)
    xs = inputs(2)
    enc.eval()
    with torch.no_grad():
        ref_outs, ref_taps = run_encoder(enc, spm, xs, uses_stem=False)  # sga None
    for guide, pass_mode in COMBOS:
        for place in PLACEMENTS:
            sga = make_sga(2, guide, pass_mode, enc.embed_dim).eval()
            enc.set_sga(sga, place)
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=sga.uses_stem)
            do = maxabs(ref_outs, outs)
            dt = taps_maxabs(ref_taps, taps)
            assert do < 1e-5 and dt < 1e-5, \
                f"켠 직후 비등가 {guide}/{pass_mode}/{place}: Δout={do:.2e} Δtap={dt:.2e}"
            enc.sga = None
    print("  [PASS] 켠 직후 등가: 4 조합 × 2 위치 모두 U=0 에서 출력·탭이 off 와 같음")


def test_U_random_effect():
    enc = make_encoder(n=2)
    spm = make_spm(2)
    xs = inputs(2)
    enc.eval()
    with torch.no_grad():
        ref_outs, ref_taps = run_encoder(enc, spm, xs, uses_stem=False)
    for guide, pass_mode in COMBOS:
        for place in PLACEMENTS:
            sga = make_sga(2, guide, pass_mode, enc.embed_dim).eval()
            randomize_U(sga)
            if pass_mode == 'offsets':
                randomize_P(sga)
            enc.set_sga(sga, place)
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=sga.uses_stem)
            do = maxabs(ref_outs, outs)
            dt = taps_maxabs(ref_taps, taps)
            if place == 'inblock':
                assert do > 1e-5 and dt > 1e-5, \
                    f"inblock {guide}/{pass_mode}: 출력·탭이 안 바뀜 Δout={do:.2e} Δtap={dt:.2e}"
            else:  # taps
                assert do < 1e-6 and dt > 1e-5, \
                    f"taps {guide}/{pass_mode}: out 은 off 와 같고 탭만 달라야 함 " \
                    f"Δout={do:.2e} Δtap={dt:.2e}"
            enc.sga = None
    print("  [PASS] U 임의값: inblock=출력·탭 변화, taps=출력 불변·탭만 변화")


def test_offset_zero_equivalence():
    torch.manual_seed(7)
    C = 16
    sga = StructureGuidedAdapter(
        num_modalities=1, embed_dim=C, bottleneck_dim=SGA_DIM, struct_dim=SGA_SDIM,
        guide='self', pass_mode='offsets', hires_dim=0, modal_indices=(0,)).eval()
    X = torch.randn(1, C, 8, 8)
    with torch.no_grad():
        Bs = sga.down[0][0](X)
        om = sga.P[0](Bs)                               # P=0 → om=0
        offset, mask = om[:, :18], 2.0 * torch.sigmoid(om[:, 18:])
        Y = sga._deform(Bs, offset, sga.W[0], mask)
        ref = F.conv2d(Bs, sga.W[0], padding=1)
    md = (Y - ref).abs().max().item()
    assert md < 1e-5, f"P=0 deform ≠ 보통 3×3 conv (max|Δ|={md:.3e})"
    randomize_P(sga)
    with torch.no_grad():
        om2 = sga.P[0](Bs)
        off2, mask2 = om2[:, :18], 2.0 * torch.sigmoid(om2[:, 18:])
        Y2 = sga._deform(Bs, off2, sga.W[0], mask2)
    md2 = (Y2 - ref).abs().max().item()
    assert md2 > 1e-5, "P 에 임의값을 넣어도 deform 결과가 그대로다"
    print(f"  [PASS] offset 0 등가: P=0 → F.conv2d 와 같음(Δ={md:.2e}), P 변경 시 달라짐")


def _nonzero_grad(p):
    return p.grad is not None and torch.count_nonzero(p.grad) > 0


def test_gradient():
    for guide, pass_mode in COMBOS:
        enc = make_encoder(n=2)
        spm = make_spm(2)
        xs = inputs(2)
        sga = make_sga(2, guide, pass_mode, enc.embed_dim)
        randomize_U(sga)
        if pass_mode == 'offsets':
            randomize_P(sga)
        enc.set_sga(sga, 'inblock')
        enc.train(); spm.train()
        enc.zero_grad(set_to_none=True); spm.zero_grad(set_to_none=True)
        outs, _ = run_encoder(enc, spm, xs, uses_stem=sga.uses_stem, capture_taps=False)
        sum(o.sum() for o in outs).backward()
        for name, p in sga.named_parameters():
            assert _nonzero_grad(p), f"{guide}/{pass_mode}: sga.{name} grad 없음/0"
        stem_grads = [p.grad for p in spm.parameters()]
        if guide == 'self':
            assert all(g is None for g in stem_grads), \
                f"{guide}: stem(spm) grad 가 흐름(없어야 함)"
        else:
            assert any(_nonzero_grad(p) for p in spm.parameters()), \
                f"{guide}: stem(spm) grad 가 0"
        enc.sga = None
    print("  [PASS] gradient: 모드별 전 SGA 파라미터 grad≠0, side 계열은 stem grad≠0, "
          "self 는 stem grad 없음")


def test_sensor_isolation():
    enc = make_encoder(n=2)
    spm = make_spm(2)
    xs = inputs(2)
    sga = make_sga(2, 'side', 'offsets', enc.embed_dim).eval()
    randomize_U(sga)
    randomize_P(sga)
    enc.set_sga(sga, 'inblock')
    # 안내 S 를 한 번만 계산해 고정(센서 입력을 바꿔도 재계산하지 않는다).
    _levels, pj = spm.forward_with_per_sensor(xs)
    guid = {'pj': pj, 'cache': {}}
    enc.set_sga_guidance(guid)
    with torch.no_grad():
        oA1 = enc(xs[0], 0)
        oB1 = enc(xs[1], 1)
    # (a) 센서 0 의 D·U 를 바꿔도 센서 1 출력 불변, 센서 0 출력은 변함.
    with torch.no_grad():
        sga.down[0][0][1].weight.normal_()
        sga.up[0][0][2].weight.normal_()
        oA2 = enc(xs[0], 0)
        oB2 = enc(xs[1], 1)
    assert torch.allclose(oB1, oB2, atol=1e-6), "센서 0 파라미터 변경이 센서 1 출력에 샜다"
    assert not torch.allclose(oA1, oA2, atol=1e-6), "센서 0 파라미터 변경이 센서 0 출력에 안 먹음"
    # (b) S 고정 + 센서 1 백본 입력만 변경 → 센서 0 출력 불변.
    xs_b1 = xs[1] + 0.5 * torch.randn_like(xs[1])
    with torch.no_grad():
        oA3 = enc(xs[0], 0)
        oB3 = enc(xs_b1, 1)
    enc.set_sga_guidance(None)
    assert torch.allclose(oA2, oA3, atol=1e-6), "센서 1 입력 변경이 센서 0 출력에 샜다"
    assert not torch.allclose(oB2, oB3, atol=1e-6), "센서 1 입력을 바꿨는데 센서 1 출력이 그대로"
    print("  [PASS] 센서 전용: A 파라미터·B 입력 변경이 상대 센서 출력에 새지 않음")


def test_hires_prior():
    names = ['img', 'depth', 'event', 'lidar']
    g = torch.Generator().manual_seed(55)
    xs = [torch.randn(1, 3, 64, 64, generator=g) for _ in names]
    for sel in ('none', 'both'):
        torch.manual_seed(0)
        a = HiResAdapter(fpn_dim=8, num_taps=4, num_modalities=4, tap_in_dim=8, dim=8,
                         stem_dim=8, n_heads=2, n_points=2, extra_extractors=1,
                         norm='gn', modal_names=names, sensor_select=sel).eval()
        # 탭 구성(sensor_select 에 맞게).
        if sel == 'both':
            taps = [[a.tap_proj[m][k](torch.randn(1, 8, 2, 2, generator=g))
                     for m in a.modal_indices] for k in range(4)]
        else:
            acc = None
            for m in a.modal_indices:
                pj = a.project_sensor_taps(m, [torch.randn(1, 8, 2, 2, generator=g)
                                               for _ in range(4)])
                acc = pj if acc is None else [p + q for p, q in zip(acc, pj)]
            taps = acc
        with torch.no_grad():
            levels, _pj = a.spm.forward_with_per_sensor(xs)
            o_prior = a(xs, taps, prior=levels)
            o_none = a(xs, taps, prior=None)
        md = maxabs(o_prior, o_none)
        assert md < 1e-5, f"hires prior={sel}: prior=levels 와 prior=None 불일치 ({md:.3e})"
    print("  [PASS] hires prior: forward(prior=levels)=forward(prior=None) (none·both)")


def test_stash():
    enc = make_encoder(n=3)
    spm = make_spm(3)
    xs = inputs(3)
    sga = make_sga(3, 'side', 'offsets', enc.embed_dim)
    enc.set_sga(sga, 'inblock')
    enc.eval()
    with torch.no_grad():
        run_encoder(enc, spm, xs, uses_stem=True)
    assert sga._last_sel is not None and len(sga._last_sel) == 3, \
        f"_last_sel 길이가 3(레벨)이 아니다: {sga._last_sel}"
    for w in sga._last_sel:
        assert w.shape[1] == 3, f"_last_sel 센서 축 크기≠3 ({tuple(w.shape)})"
        s = w.sum(dim=1)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-5), "_last_sel 센서 축 합≠1"
    assert sga._last_offset_absmean is not None and len(sga._last_offset_absmean) == 4, \
        f"_last_offset_absmean 길이가 4 가 아니다: {sga._last_offset_absmean}"
    # 학습 모드에서는 채우지 않는다.
    enc.train(); spm.train()
    enc.zero_grad(set_to_none=True)
    outs, _ = run_encoder(enc, spm, xs, uses_stem=True, capture_taps=False)
    sum(o.sum() for o in outs).backward()
    assert sga._last_sel is None and sga._last_offset_absmean is None, \
        "학습 모드에서 stash 가 채워졌다"
    print("  [PASS] stash: eval 에서 _last_sel 센서 축 합 1·_last_offset_absmean 길이 4, "
          "train 에서 둘 다 None")


def test_patch14_single_sensor():
    # 사전학습 없이 patch14 백본. 환경에 있는 이름을 쓰도록 fallback 을 둔다.
    enc = make_encoder(backbone='vit_small_patch14_dinov2',
                       fallback='vit_small_patch14_reg4_dinov2', img_size=126, n=1)
    spm = make_spm(1)
    xs = inputs(1, S=126)
    sga = make_sga(1, 'side', 'offsets', enc.embed_dim)
    randomize_U(sga)
    randomize_P(sga)
    enc.set_sga(sga, 'inblock')
    enc.train(); spm.train()
    enc.zero_grad(set_to_none=True); spm.zero_grad(set_to_none=True)
    outs, _ = run_encoder(enc, spm, xs, uses_stem=True, capture_taps=False)
    sum(o.sum() for o in outs).backward()
    assert any(_nonzero_grad(p) for p in sga.parameters()), "patch14: SGA grad 전무"
    print(f"  [PASS] patch14({enc.backbone_name}) 126×126 센서1: forward·backward 성공")


def test_autocast_bf16():
    enc = make_encoder(n=2)
    spm = make_spm(2)
    xs = inputs(2)
    sga = make_sga(2, 'side', 'offsets', enc.embed_dim).eval()
    randomize_U(sga)
    randomize_P(sga)
    enc.set_sga(sga, 'inblock')
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        outs, _ = run_encoder(enc, spm, xs, uses_stem=True, capture_taps=False)
    assert len(outs) == 2 and all(torch.isfinite(o.float()).all() for o in outs), \
        "bf16 autocast forward 결과에 NaN/Inf"
    print("  [PASS] autocast bf16: side/offsets forward 오류 없이 실행")


def test_apply_default_equivalence():
    """11. 기본값 등가: apply_indices=None 과 tuple(range(n)) 의 state_dict 가
    키·값까지 같다(같은 시드)."""
    n, C = 4, 16
    for guide, pass_mode in [('side', 'offsets'), ('self', 'offsets'), ('side', 'values')]:
        sd0 = make_sga(n, guide, pass_mode, C, apply_indices=None).state_dict()
        sd1 = make_sga(n, guide, pass_mode, C, apply_indices=tuple(range(n))).state_dict()
        assert set(sd0) == set(sd1), \
            f"{guide}/{pass_mode}: state_dict 키가 다르다"
        for k in sd0:
            assert torch.equal(sd0[k], sd1[k]), \
                f"{guide}/{pass_mode}: '{k}' 값이 다르다"
    print("  [PASS] apply 기본값 등가: None 과 tuple(range(n)) 의 state_dict 키·값 동일")


def test_apply_partial():
    """12. 일부 센서만(n=4, apply=(1,2,3)): 센서0 자리 키 없음, 센서0 출력·탭이
    SGA 없음과 정확히 같고 센서1·2·3 은 달라짐, 전 파라미터 grad≠0, 파라미터 수가
    센서0 의 up[0]·down[0] 몫만큼 적음."""
    n = 4
    for guide, pass_mode in [('side', 'offsets'), ('side', 'values')]:
        for place in PLACEMENTS:
            enc = make_encoder(n=n); spm = make_spm(n); xs = inputs(n)
            enc.eval()
            with torch.no_grad():
                ref_outs, ref_taps = run_encoder(enc, spm, xs, uses_stem=False)  # SGA 없음
            sga = make_sga(n, guide, pass_mode, enc.embed_dim, apply_indices=(1, 2, 3)).eval()
            sd = sga.state_dict()
            assert not any(k.startswith('up.0.') or k.startswith('down.0.') for k in sd), \
                f"{guide}/{pass_mode}: 센서0 파라미터 키(up.0./down.0.)가 남아 있다"
            # 파라미터 수: 전 센서판에서 센서0 의 up[0]·down[0] 몫을 세어 비교.
            full = make_sga(n, guide, pass_mode, enc.embed_dim, apply_indices=None)
            n0 = sum(p.numel() for p in full.up[0].parameters())
            if full.down is not None:
                n0 += sum(p.numel() for p in full.down[0].parameters())
            d_params = (sum(p.numel() for p in full.parameters())
                        - sum(p.numel() for p in sga.parameters()))
            assert d_params == n0, \
                f"{guide}/{pass_mode}: 파라미터 수 차이 {d_params} != 센서0 몫 {n0}"
            randomize_U(sga)
            randomize_P(sga)
            enc.set_sga(sga, place)
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=sga.uses_stem)
            d0 = (ref_outs[0] - outs[0]).abs().max().item()
            dt0 = max((u - v).abs().max().item() for u, v in zip(ref_taps[0], taps[0]))
            assert d0 == 0.0, f"{guide}/{pass_mode}/{place}: 센서0 출력이 SGA 없음과 다르다 ({d0:.2e})"
            assert dt0 == 0.0, f"{guide}/{pass_mode}/{place}: 센서0 탭이 SGA 없음과 다르다 ({dt0:.2e})"
            for i in (1, 2, 3):
                di = (ref_outs[i] - outs[i]).abs().max().item()
                dti = max((u - v).abs().max().item() for u, v in zip(ref_taps[i], taps[i]))
                if place == 'inblock':
                    assert di > 1e-6 and dti > 1e-6, \
                        f"{guide}/{pass_mode}/inblock: 센서{i} 출력·탭이 안 바뀜 ({di:.2e},{dti:.2e})"
                else:   # taps: 출력 불변·탭만 변화
                    assert di == 0.0 and dti > 1e-6, \
                        f"{guide}/{pass_mode}/taps: 센서{i} out≠0 혹은 tap 불변 ({di:.2e},{dti:.2e})"
            # backward: 남은 전 SGA 파라미터 grad≠0 (쓰이지 않는 파라미터 없음).
            enc.train(); spm.train()
            enc.zero_grad(set_to_none=True); spm.zero_grad(set_to_none=True)
            g_outs, g_taps = run_encoder(enc, spm, xs, uses_stem=sga.uses_stem, capture_taps=True)
            loss = sum(o.sum() for o in g_outs) + sum(t.sum() for tp in g_taps for t in tp)
            loss.backward()
            for name, p in sga.named_parameters():
                assert _nonzero_grad(p), f"{guide}/{pass_mode}/{place}: sga.{name} grad 없음/0"
            enc.sga = None
    print("  [PASS] apply 일부 센서(1,2,3): 센서0 키·출력·탭 불변, 1·2·3 변화, "
          "전 파라미터 grad≠0, 파라미터 수 센서0 몫만큼 감소")


def test_runtime_skip():
    """13. 실행 중 건너뛰기: 전 센서 SGA(side/offsets)에서 _sga_skip_modal={0} 이면
    센서0 은 SGA 없음과 정확히 같고 나머지는 건너뛰기 전과 같다. frozenset() 로
    되돌리면 건너뛰기 전으로 복귀."""
    n = 4
    for place in PLACEMENTS:
        enc = make_encoder(n=n); spm = make_spm(n); xs = inputs(n)
        enc.eval()
        with torch.no_grad():
            ref_outs, ref_taps = run_encoder(enc, spm, xs, uses_stem=False)      # SGA 없음
        sga = make_sga(n, 'side', 'offsets', enc.embed_dim).eval()
        randomize_U(sga); randomize_P(sga)
        enc.set_sga(sga, place)
        with torch.no_grad():
            base_outs, base_taps = run_encoder(enc, spm, xs, uses_stem=True)      # 건너뛰기 전
        enc._sga_skip_modal = frozenset({0})
        with torch.no_grad():
            skip_outs, skip_taps = run_encoder(enc, spm, xs, uses_stem=True)
        d0 = (ref_outs[0] - skip_outs[0]).abs().max().item()
        dt0 = max((u - v).abs().max().item() for u, v in zip(ref_taps[0], skip_taps[0]))
        assert d0 == 0.0 and dt0 == 0.0, \
            f"{place}: 건너뛴 센서0 이 SGA 없음과 다르다 (out {d0:.2e}, tap {dt0:.2e})"
        for i in (1, 2, 3):
            di = (base_outs[i] - skip_outs[i]).abs().max().item()
            dti = max((u - v).abs().max().item() for u, v in zip(base_taps[i], skip_taps[i]))
            assert di == 0.0 and dti == 0.0, \
                f"{place}: 센서{i} 가 건너뛰기 전과 다르다 (out {di:.2e}, tap {dti:.2e})"
        enc._sga_skip_modal = frozenset()
        with torch.no_grad():
            back_outs, back_taps = run_encoder(enc, spm, xs, uses_stem=True)
        for i in range(n):
            dbi = (base_outs[i] - back_outs[i]).abs().max().item()
            dbt = max((u - v).abs().max().item() for u, v in zip(base_taps[i], back_taps[i]))
            assert dbi == 0.0 and dbt == 0.0, \
                f"{place}: frozenset() 복귀 후 센서{i} 가 건너뛰기 전과 다르다 ({dbi:.2e},{dbt:.2e})"
        enc.sga = None
    print("  [PASS] 실행 중 건너뛰기: skip={0} 이면 센서0=SGA없음·나머지 불변, "
          "복귀 시 원복(inblock·taps)")


def test_side_private_partial():
    """14. side_private + 일부 센서: ('side_private','offsets'), apply=(1,2,3) 에서
    오류 없이 돌고 센서0 은 그대로."""
    n = 4
    for place in PLACEMENTS:
        enc = make_encoder(n=n); spm = make_spm(n); xs = inputs(n)
        enc.eval()
        with torch.no_grad():
            ref_outs, ref_taps = run_encoder(enc, spm, xs, uses_stem=False)
        sga = make_sga(n, 'side_private', 'offsets', enc.embed_dim,
                       apply_indices=(1, 2, 3)).eval()
        randomize_U(sga); randomize_P(sga)
        enc.set_sga(sga, place)
        with torch.no_grad():
            outs, taps = run_encoder(enc, spm, xs, uses_stem=sga.uses_stem)
        d0 = (ref_outs[0] - outs[0]).abs().max().item()
        dt0 = max((u - v).abs().max().item() for u, v in zip(ref_taps[0], taps[0]))
        assert d0 == 0.0 and dt0 == 0.0, \
            f"side_private/{place}: 센서0 이 변했다 (out {d0:.2e}, tap {dt0:.2e})"
        changed = any(
            ((ref_outs[i] - outs[i]).abs().max().item() > 1e-6) if place == 'inblock'
            else (max((u - v).abs().max().item() for u, v in zip(ref_taps[i], taps[i])) > 1e-6)
            for i in (1, 2, 3))
        assert changed, f"side_private/{place}: 적용 센서(1,2,3)가 하나도 안 바뀜"
        enc.sga = None
    print("  [PASS] side_private + 일부 센서: 오류 없이 실행·센서0 불변·적용 센서 변화")


def test_runtime_skip_point():
    """15. 실행 중 지점 건너뛰기: 전 센서 SGA(side/offsets)에서 _sga_skip_point 로
    삽입 지점(탭 슬롯)을 골라 끈다. inblock={0,1,2,3}→모든 센서의 출력·탭이 SGA 없음과
    정확히 같고, {3}→탭 0·1·2 불변·탭3·출력 변화, {0}→탭0=SGA없음·출력 변화,
    frozenset()→건너뛰기 전으로 복귀. taps={1}→탭1=SGA없음·탭 0·2·3·출력 불변."""
    n = 4
    for place in PLACEMENTS:
        enc = make_encoder(n=n); spm = make_spm(n); xs = inputs(n)
        enc.eval()
        with torch.no_grad():
            ref_outs, ref_taps = run_encoder(enc, spm, xs, uses_stem=False)      # SGA 없음
        sga = make_sga(n, 'side', 'offsets', enc.embed_dim).eval()
        randomize_U(sga); randomize_P(sga)
        enc.set_sga(sga, place)
        with torch.no_grad():
            base_outs, base_taps = run_encoder(enc, spm, xs, uses_stem=True)      # 건너뛰기 전

        def _d(a, b):
            return (a - b).abs().max().item()

        if place == 'inblock':
            # 전 지점 끔 → 모든 센서의 출력·탭이 SGA 없음과 정확히 같다.
            enc._sga_skip_point = frozenset({0, 1, 2, 3})
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=True)
            for i in range(n):
                assert _d(ref_outs[i], outs[i]) == 0.0, \
                    f"inblock 전 지점: 센서{i} 출력이 SGA 없음과 다르다"
                for j in range(4):
                    assert _d(ref_taps[i][j], taps[i][j]) == 0.0, \
                        f"inblock 전 지점: 센서{i} 탭{j} 이 SGA 없음과 다르다"
            # 마지막만 끔 → 탭 0·1·2 는 건너뛰기 전과 같고 탭 3·최종 출력은 다르다.
            enc._sga_skip_point = frozenset({3})
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=True)
            for i in range(n):
                for j in range(3):
                    assert _d(base_taps[i][j], taps[i][j]) == 0.0, \
                        f"inblock {{3}}: 센서{i} 탭{j} 이 건너뛰기 전과 다르다"
                assert _d(base_taps[i][3], taps[i][3]) > 1e-6, \
                    f"inblock {{3}}: 센서{i} 탭3 이 건너뛰기 전과 같다"
                assert _d(base_outs[i], outs[i]) > 1e-6, \
                    f"inblock {{3}}: 센서{i} 최종 출력이 건너뛰기 전과 같다"
            # 첫 지점만 끔 → 탭 0 은 SGA 없음과 같고 최종 출력은 건너뛰기 전과 다르다.
            enc._sga_skip_point = frozenset({0})
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=True)
            for i in range(n):
                assert _d(ref_taps[i][0], taps[i][0]) == 0.0, \
                    f"inblock {{0}}: 센서{i} 탭0 이 SGA 없음과 다르다"
                assert _d(base_outs[i], outs[i]) > 1e-6, \
                    f"inblock {{0}}: 센서{i} 최종 출력이 건너뛰기 전과 같다"
        else:   # taps: 최종 출력은 건너뛰기 전과 정확히 같다(배치가 출력을 안 바꾼다).
            enc._sga_skip_point = frozenset({1})
            with torch.no_grad():
                outs, taps = run_encoder(enc, spm, xs, uses_stem=True)
            for i in range(n):
                assert _d(ref_taps[i][1], taps[i][1]) == 0.0, \
                    f"taps {{1}}: 센서{i} 탭1 이 SGA 없음과 다르다"
                for j in (0, 2, 3):
                    assert _d(base_taps[i][j], taps[i][j]) == 0.0, \
                        f"taps {{1}}: 센서{i} 탭{j} 이 건너뛰기 전과 다르다"
                assert _d(base_outs[i], outs[i]) == 0.0, \
                    f"taps {{1}}: 센서{i} 최종 출력이 건너뛰기 전과 다르다"
        # frozenset() 복귀 → 건너뛰기 전의 출력·탭으로 정확히 돌아온다.
        enc._sga_skip_point = frozenset()
        with torch.no_grad():
            back_outs, back_taps = run_encoder(enc, spm, xs, uses_stem=True)
        for i in range(n):
            assert _d(base_outs[i], back_outs[i]) == 0.0, \
                f"{place}: 복귀 후 센서{i} 출력이 건너뛰기 전과 다르다"
            for j in range(4):
                assert _d(base_taps[i][j], back_taps[i][j]) == 0.0, \
                    f"{place}: 복귀 후 센서{i} 탭{j} 이 건너뛰기 전과 다르다"
        enc.sga = None
    print("  [PASS] 실행 중 지점 건너뛰기: inblock 전지점=SGA없음·{3}/{0} 지점별·복귀 원복, "
          "taps {1}=탭만 끔·출력 불변")


def _randomize_sensor_heads(sga):
    with torch.no_grad():
        for per_sensor in sga.P:
            for conv in per_sensor:
                conv.weight.normal_(std=0.1)
                conv.bias.normal_(std=0.1)


def test_head_default_equivalence():
    a = make_sga(3, 'side', 'offsets', 16).state_dict()
    b = make_sga(3, 'side', 'offsets', 16,
                 offset_head='shared', guide_weights=False).state_dict()
    assert a.keys() == b.keys(), "기본 머리 옵션 명시 후 state_dict 키가 달라졌다"
    for name in a:
        assert torch.equal(a[name], b[name]), f"기본 머리 옵션 명시 후 {name} 값이 달라졌다"
    print("  [PASS] 머리 기본값 등가: 명시·생략 시 state_dict 키·값 동일")


def test_per_sensor_structure():
    n = 3
    sga = make_sga(n, 'side', 'offsets', 16, offset_head='per_sensor')
    sd = sga.state_dict()
    head_keys = [key for key in sd if key.startswith('P.') and key.endswith('.weight')]
    assert len(head_keys) == n * 4, f"센서 전용 머리 수가 {n * 4}개가 아니다"
    assert all(f'P.{s}.{k}.weight' in sd for s in range(n) for k in range(4)), \
        "센서 전용 머리 키가 빠졌다"
    assert not any(f'P.{k}.weight' in sd for k in range(4)), "공유 머리 키가 남았다"
    for per_sensor in sga.P:
        for conv in per_sensor:
            assert torch.count_nonzero(conv.weight) == 0 and torch.count_nonzero(conv.bias) == 0, \
                "센서 전용 머리가 0 초기화되지 않았다"
    enc = make_encoder(n=n)
    spm = make_spm(n)
    partial = make_sga(n, 'side', 'offsets', enc.embed_dim, apply_indices=(1, 2),
                       offset_head='per_sensor').eval()
    assert not any(key.startswith('P.0.') for key in partial.state_dict()), \
        "미적용 센서의 머리 파라미터가 남았다"
    enc.set_sga(partial, 'inblock')
    enc.eval()
    with torch.no_grad():
        outs, _ = run_encoder(enc, spm, inputs(n), uses_stem=True)
    assert len(outs) == n and all(torch.isfinite(o).all() for o in outs), \
        "일부 센서 적용 시 forward 가 실패했다"
    print("  [PASS] 센서 전용 머리 구조: n×4 키·0 초기화·미적용 센서 키 없음·forward 성공")


def test_per_sensor_init_equivalence():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    xs = inputs(n)
    enc.eval()
    for use_weights in (False, True):
        shared = make_sga(n, 'side', 'offsets', enc.embed_dim).eval()
        private = make_sga(n, 'side', 'offsets', enc.embed_dim,
                           offset_head='per_sensor', guide_weights=use_weights).eval()
        randomize_U(shared)
        common = shared.state_dict()
        with torch.no_grad():
            for name, param in private.state_dict().items():
                if not name.startswith('P.'):
                    param.copy_(common[name])
        enc.set_sga(shared, 'inblock')
        with torch.no_grad():
            base_outs, base_taps = run_encoder(enc, spm, xs, uses_stem=True)
        enc.set_sga(private, 'inblock')
        with torch.no_grad():
            outs, taps = run_encoder(enc, spm, xs, uses_stem=True)
        assert maxabs(base_outs, outs) <= 1e-6 and taps_maxabs(base_taps, taps) <= 1e-6, \
            f"센서 전용 초기 등가 실패 (guide_weights={use_weights})"
    print("  [PASS] 센서 전용 초기 등가: 무게 입력 꺼짐·켜짐 모두 공유 머리 출력·탭과 동일")


def test_per_sensor_isolation():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    xs = inputs(n)
    sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                   offset_head='per_sensor').eval()
    randomize_U(sga)
    _randomize_sensor_heads(sga)
    sga.stash_guidance = True
    enc.set_sga(sga, 'inblock')
    enc.eval()
    with torch.no_grad():
        before, _ = run_encoder(enc, spm, xs, uses_stem=True)
    assert any(not torch.equal(sga._last_om[(0, k)], sga._last_om[(1, k)])
               for k in range(4)), "센서별 머리의 오프셋·변조가 같다"
    with torch.no_grad():
        for conv in sga.P[1]:
            conv.weight.add_(torch.randn_like(conv.weight) * 0.1)
        after, _ = run_encoder(enc, spm, xs, uses_stem=True)
    assert torch.equal(before[0], after[0]), "센서 1 머리 변경이 센서 0 출력에 샜다"
    assert not torch.allclose(before[1], after[1], atol=1e-6), \
        "센서 1 머리 변경이 자기 출력에 반영되지 않았다"
    print("  [PASS] 센서 전용 격리: 센서 1 머리 변경 시 자기 출력만 변화·센서별 om 차이")


def test_guide_weights():
    n, C = 2, 16
    spm = make_spm(n)
    _levels, pj = spm.forward_with_per_sensor(inputs(n))
    pj = [[p.detach() for p in level] for level in pj]
    sga = make_sga(n, 'side', 'offsets', C, guide_weights=True).eval()
    randomize_U(sga)
    assert sga.n_weight_ch == 3 * n and all(
        conv.in_channels == SGA_SDIM + 3 * n for conv in sga.P), \
        "무게 입력 채널 수가 맞지 않는다"
    X = torch.randn(1, C, 8, 8)

    def forward():
        return sga.apply(X, 0, 0, {'pj': pj, 'cache': {}})

    with torch.no_grad():
        base = forward()
        sga.P[0].weight[:, SGA_SDIM:].normal_(std=0.1)
        equal = forward()
    assert torch.equal(base, equal), "균등 센서 무게의 Wg=0 인데 출력이 변했다"
    with torch.no_grad():
        for sel in sga.fold.sel:
            sel.weight.normal_(std=0.1)
        unequal = forward()
        weight_ch = sga.P[0].weight[:, SGA_SDIM:].clone()
        sga.P[0].weight[:, SGA_SDIM:].zero_()
        without_weights = forward()
        sga.P[0].weight[:, SGA_SDIM:].copy_(weight_ch)
    assert not torch.allclose(unequal, without_weights, atol=1e-6), \
        "불균등 센서 무게에서 무게 채널 머리 변경이 출력에 반영되지 않았다"

    sga.train()
    sga.zero_grad(set_to_none=True)
    forward().sum().backward()
    assert all(sel.weight.grad is None or torch.count_nonzero(sel.weight.grad) == 0
               for sel in sga.fold.sel), "detach 된 Wg 가 fold.sel 에 gradient 를 흘렸다"
    sga.zero_grad(set_to_none=True)
    with torch.no_grad():
        sga.P[0].weight[:, :SGA_SDIM].normal_(std=0.1)
    forward().sum().backward()
    assert any(_nonzero_grad(sel.weight) for sel in sga.fold.sel), \
        "S 채널을 켜도 fold.sel gradient 가 0 이다"
    print("  [PASS] 안내 무게 입력: 채널 수·균등 0·불균등 효과·Wg detach·S gradient 확인")


def test_guidance_stash():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    xs = inputs(n)
    sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                   offset_head='per_sensor', guide_weights=True)
    enc.set_sga(sga, 'inblock')
    enc.eval()
    with torch.no_grad():
        run_encoder(enc, spm, xs, uses_stem=True)
    assert sga._last_om is None, "기본 stash_guidance=False 에서 om 이 저장됐다"
    sga.stash_guidance = True
    with torch.no_grad():
        outs, _ = run_encoder(enc, spm, xs, uses_stem=True)
    assert set(sga._last_om) == {(s, k) for s in range(n) for k in range(4)}, \
        "평가 om stash 의 센서·지점 키가 맞지 않는다"
    h, w = outs[0].shape[-2:]
    assert all(v.shape == (1, 27, h, w) and not v.requires_grad
               for v in sga._last_om.values()), "om stash 모양 또는 detach 가 맞지 않는다"
    assert sga._last_sel is not None and len(sga._last_sel) == 3, \
        "무게 입력에서 평가 sel stash 가 비었다"
    assert sga._last_offset_absmean is not None and len(sga._last_offset_absmean) == 4, \
        "무게 입력에서 평가 offset stash 가 비었다"
    enc.train(); spm.train()
    run_encoder(enc, spm, xs, uses_stem=True, capture_taps=False)
    assert sga._last_om is None and sga._last_sel is None and \
        sga._last_offset_absmean is None, "학습 모드에서 분석 stash 가 채워졌다"
    print("  [PASS] 안내 stash: 평가에서 om 센서×지점·기존 stash 채움, 기본·학습에서 om 없음")


def test_per_sensor_gradient():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    xs = inputs(n)
    sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                   offset_head='per_sensor', guide_weights=True)
    randomize_U(sga)
    _randomize_sensor_heads(sga)
    with torch.no_grad():
        for sel in sga.fold.sel:
            sel.weight.normal_(std=0.1)
    enc.set_sga(sga, 'inblock')
    enc.train(); spm.train()
    enc.zero_grad(set_to_none=True); spm.zero_grad(set_to_none=True)
    outs, _ = run_encoder(enc, spm, xs, uses_stem=True, capture_taps=False)
    sum(o.sum() for o in outs).backward()
    for name, param in sga.named_parameters():
        assert _nonzero_grad(param), f"센서 전용·무게 입력: sga.{name} gradient 가 없음/0"
    print("  [PASS] 센서 전용 gradient: 무게 입력 포함 전 SGA 파라미터 grad≠0")


def test_head_option_errors():
    cases = [
        ('self', 'offsets', 'per_sensor', False),
        ('side_private', 'offsets', 'per_sensor', False),
        ('side', 'values', 'per_sensor', False),
        ('self', 'offsets', 'shared', True),
        ('side_private', 'offsets', 'shared', True),
        ('side', 'offsets', 'unknown', False),
    ]
    for guide, pass_mode, head, weights in cases:
        try:
            make_sga(2, guide, pass_mode, 16, offset_head=head, guide_weights=weights)
        except ValueError:
            continue
        raise AssertionError(f"잘못된 머리 옵션 조합이 허용됐다: {guide}/{pass_mode}/{head}/{weights}")
    print("  [PASS] 머리 옵션 오류: 잘못된 guide·pass·offset_head 조합 거부")


def test_per_sensor_autocast():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                   offset_head='per_sensor', guide_weights=True).eval()
    randomize_U(sga)
    _randomize_sensor_heads(sga)
    enc.set_sga(sga, 'inblock')
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        outs, _ = run_encoder(enc, spm, inputs(n), uses_stem=True, capture_taps=False)
    assert len(outs) == n and all(torch.isfinite(o.float()).all() for o in outs), \
        "센서 전용·무게 입력 bf16 autocast 결과에 NaN/Inf"
    print("  [PASS] 센서 전용 autocast bf16: 무게 입력 포함 forward 유한")


def test_contrast_default_equivalence():
    n, C = 3, 16
    torch.manual_seed(2)
    a = StructureGuidedAdapter(
        num_modalities=n, embed_dim=C, bottleneck_dim=SGA_DIM,
        struct_dim=SGA_SDIM, guide='side', pass_mode='offsets', hires_dim=HDIM,
        modal_indices=tuple(range(n)), apply_indices=None,
        offset_head='shared', guide_weights=False).state_dict()
    b = make_sga(n, 'side', 'offsets', C, guide_contrast=False).state_dict()
    assert a.keys() == b.keys(), "기본 대비 옵션 명시 후 state_dict 키가 달라졌다"
    for name in a:
        assert torch.equal(a[name], b[name]), f"기본 대비 옵션 명시 후 {name} 값이 달라졌다"
    for use_weights, expected in ((False, SGA_SDIM + 2 * n),
                                  (True, SGA_SDIM + 3 * n + 2 * n)):
        sga = make_sga(n, 'side', 'offsets', C, guide_weights=use_weights,
                       guide_contrast=True)
        assert sga.n_contrast_ch == 2 * n and all(
            conv.in_channels == expected for conv in sga.P), \
            f"대비 입력 채널 수가 맞지 않는다 (guide_weights={use_weights})"
    print("  [PASS] 대비 기본값 등가: state_dict 키·값 동일, 단독·무게 병용 채널 수 확인")


def test_contrast_values():
    n, C, size = 2, 16, 256
    h = w = size // 16
    spm = make_spm(n).eval()
    sga = make_sga(n, 'side', 'offsets', C, guide_contrast=True).eval()
    X = torch.randn(1, C, h, w)
    xs = inputs(n, S=size)

    def contrast_for(sensor_inputs):
        with torch.no_grad():
            _levels, pj = spm.forward_with_per_sensor(sensor_inputs)
            sga._reset_stash()
            guidance = {'pj': pj, 'cache': {}}
            sga.apply(X, 0, 0, guidance)
            Cg = sga._last_contrast
            assert guidance['cache']['G'].shape[1] == SGA_SDIM + 2 * n, \
                "안내 G 의 대비 채널이 빠졌다"
            assert guidance['cache']['Cg'] is Cg, "대비 stash 와 캐시가 다르다"
            return Cg

    normal = contrast_for(xs)
    assert normal.shape == (1, 2 * n, h, w) and not normal.requires_grad, \
        "국소 대비 모양 또는 detach 가 맞지 않는다"
    for k in range(2):
        sensor_sum = normal[:, k * n:(k + 1) * n].sum(dim=1)
        assert sensor_sum.abs().max().item() < 1e-3, \
            f"c{k + 2} 대비 센서 축 합이 0 에서 멀다"

    zero = [x.clone() for x in xs]
    zero[0].zero_()
    all_zero = contrast_for(zero)
    half = [x.clone() for x in xs]
    half[0][..., :, :size // 2] = 0
    half_zero = contrast_for(half)
    bounds = []
    for k in range(2):
        ch = k * n
        missing = all_zero[0, ch, 1:-1, 1:-1]
        present = normal[0, ch, 1:-1, 1:-1]
        left = half_zero[0, ch, 2:-2, 2:h // 2 - 2]
        right = half_zero[0, ch, 2:-2, h // 2 + 2:-2]
        assert missing.max().item() <= -0.98, \
            f"c{k + 2} 전체 0 센서의 안쪽 대비가 -1 에 가깝지 않다"
        assert present.min().item() > -0.9, \
            f"c{k + 2} 정상 센서의 안쪽 대비가 너무 낮다"
        assert left.max().item() <= -0.9, \
            f"c{k + 2} 왼쪽 0 영역의 안쪽 대비가 낮지 않다"
        assert right.min().item() > -0.9, \
            f"c{k + 2} 오른쪽 정상 영역의 안쪽 대비가 너무 낮다"
        bounds.append(tuple((v.min().item(), v.max().item())
                            for v in (missing, present, left, right)))
    for k, (missing, present, left, right) in enumerate(bounds, start=2):
        print(f"  [PASS] 대비 값 c{k}: 전체 0 안쪽={missing}, 정상={present}, "
              f"절반 0 왼쪽={left}, 오른쪽={right}")


def test_contrast_detach():
    n, C = 2, 16
    spm = make_spm(n).train()
    sga = make_sga(n, 'side', 'offsets', C, guide_contrast=True).train()
    randomize_U(sga)
    X = torch.randn(1, C, 8, 8)
    xs = inputs(n)
    with torch.no_grad():
        head = sga.P[0]
        head.weight.zero_()
        head.bias.zero_()
        head.weight[:, SGA_SDIM:].normal_(std=0.1)

    def backward():
        sga.zero_grad(set_to_none=True); spm.zero_grad(set_to_none=True)
        _levels, pj = spm.forward_with_per_sensor(xs)
        sga.apply(X, 0, 0, {'pj': pj, 'cache': {}}).sum().backward()

    backward()
    for label, module in (('stem', spm), ('fold', sga.fold)):
        assert all(p.grad is None or torch.count_nonzero(p.grad) == 0
                   for p in module.parameters()), \
            f"대비 채널만 사용했는데 {label} 에 gradient 가 흘렀다"
    assert sga._last_contrast is None, "학습 모드에서 대비 stash 가 채워졌다"
    with torch.no_grad():
        sga.P[0].weight[:, :SGA_SDIM].normal_(std=0.1)
    backward()
    assert any(_nonzero_grad(p) for p in sga.fold.parameters()), \
        "S 채널을 켜도 fold 에 gradient 가 흐르지 않는다"
    print("  [PASS] 대비 detach: 대비 채널만 사용 시 stem·fold grad=0, S 채널은 fold grad≠0")


def test_contrast_reaches_other_sensors():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    xs = inputs(n)
    zero = [x.clone() for x in xs]
    zero[0].zero_()
    enc.eval(); spm.eval()
    for use_contrast in (True, False):
        sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                       offset_head='per_sensor', guide_contrast=use_contrast).eval()
        sga.stash_guidance = True
        with torch.no_grad():
            for per_sensor in sga.P:
                for head in per_sensor:
                    head.weight.zero_()
                    head.bias.normal_(std=0.1)
                    if use_contrast:
                        head.weight[:, SGA_SDIM:].normal_(std=0.1)
        enc.set_sga(sga, 'inblock')
        with torch.no_grad():
            run_encoder(enc, spm, xs, uses_stem=True, capture_taps=False)
            before = [sga._last_om[(1, k)].clone() for k in range(4)]
            run_encoder(enc, spm, zero, uses_stem=True, capture_taps=False)
            after = [sga._last_om[(1, k)] for k in range(4)]
        if use_contrast:
            assert any(not torch.allclose(a, b, atol=1e-6)
                       for a, b in zip(before, after)), \
                "센서 0 결측 정보가 센서 1 의 om 에 전달되지 않았다"
        else:
            assert all(torch.equal(a, b) for a, b in zip(before, after)), \
                "대비 입력이 없고 S 가 꺼졌는데 센서 1 의 om 이 변했다"
    print("  [PASS] 대비 센서 전달: 센서 0 결측 시 센서 1 om 변화, 대비 없으면 동일")


def test_contrast_init_equivalence():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    xs = inputs(n)
    enc.eval(); spm.eval()
    for use_weights in (False, True):
        shared = make_sga(n, 'side', 'offsets', enc.embed_dim).eval()
        private = make_sga(n, 'side', 'offsets', enc.embed_dim,
                           offset_head='per_sensor', guide_weights=use_weights,
                           guide_contrast=True).eval()
        randomize_U(shared)
        common = shared.state_dict()
        with torch.no_grad():
            for name, param in private.state_dict().items():
                if not name.startswith('P.'):
                    param.copy_(common[name])
        enc.set_sga(shared, 'inblock')
        with torch.no_grad():
            base_outs, base_taps = run_encoder(enc, spm, xs, uses_stem=True)
        enc.set_sga(private, 'inblock')
        with torch.no_grad():
            outs, taps = run_encoder(enc, spm, xs, uses_stem=True)
        assert maxabs(base_outs, outs) <= 1e-6 and taps_maxabs(base_taps, taps) <= 1e-6, \
            f"대비 머리 초기 등가 실패 (guide_weights={use_weights})"
    print("  [PASS] 대비 초기 등가: 무게 입력 꺼짐·켜짐 모두 공유 머리 출력·탭과 동일")


def test_contrast_gradient():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                   offset_head='per_sensor', guide_weights=True,
                   guide_contrast=True)
    randomize_U(sga)
    _randomize_sensor_heads(sga)
    with torch.no_grad():
        for sel in sga.fold.sel:
            sel.weight.normal_(std=0.1)
    enc.set_sga(sga, 'inblock')
    enc.train(); spm.train()
    enc.zero_grad(set_to_none=True); spm.zero_grad(set_to_none=True)
    outs, _ = run_encoder(enc, spm, inputs(n), uses_stem=True, capture_taps=False)
    sum(o.sum() for o in outs).backward()
    for name, param in sga.named_parameters():
        assert _nonzero_grad(param), f"대비·무게 입력: sga.{name} gradient 가 없음/0"
    print("  [PASS] 대비 gradient: 센서 전용·무게 입력 포함 전 SGA 파라미터 grad≠0")


def test_contrast_option_errors():
    for guide, pass_mode in (('self', 'offsets'), ('side_private', 'offsets'),
                             ('side', 'values')):
        try:
            make_sga(2, guide, pass_mode, 16, guide_contrast=True)
        except ValueError as exc:
            assert 'GUIDE_CONTRAST' in str(exc), \
                f"대비 옵션 오류 메시지에 GUIDE_CONTRAST 가 없다: {exc}"
            continue
        raise AssertionError(f"잘못된 대비 옵션 조합이 허용됐다: {guide}/{pass_mode}")
    print("  [PASS] 대비 옵션 오류: self·side_private·values 조합 거부")


def test_contrast_autocast():
    n = 2
    enc = make_encoder(n=n)
    spm = make_spm(n)
    sga = make_sga(n, 'side', 'offsets', enc.embed_dim,
                   offset_head='per_sensor', guide_contrast=True).eval()
    randomize_U(sga)
    _randomize_sensor_heads(sga)
    enc.set_sga(sga, 'inblock')
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        outs, _ = run_encoder(enc, spm, inputs(n), uses_stem=True, capture_taps=False)
    assert len(outs) == n and all(torch.isfinite(o.float()).all() for o in outs), \
        "대비 입력 bf16 autocast 결과에 NaN/Inf"
    assert sga._last_contrast is not None and sga._last_contrast.dtype == torch.float32, \
        "autocast 아래 국소 대비가 float32 로 계산되지 않았다"
    print("  [PASS] 대비 autocast bf16: 센서 전용 forward 유한·대비 float32")


def _xg_guidance(n, C=16, src=None):
    pj = [[torch.randn(1, HDIM, size, size) for _ in range(n)]
          for size in (32, 16, 8, 8)]
    if src is None:
        src = [[torch.randn(1, C, 8, 8) for _ in range(4)] for _ in range(n)]
    return {'pj': pj, 'src': src, 'cache': {}}


def test_xg_default_equivalence():
    a = make_sga(3, 'side', 'offsets', 16, offset_head='per_sensor').state_dict()
    b = make_sga(3, 'side', 'offsets', 16, offset_head='per_sensor',
                 exchange='none', res_gate='none').state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), \
        "교환·게이트 기본값의 state_dict 가 달라졌다"
    for exchange, gate, channels in (('guided', 'none', 30),
                                     ('none', 'sensor_softmax', 28),
                                     ('guided', 'sensor_softmax', 31)):
        sga = make_sga(3, 'side', 'offsets', 16, offset_head='per_sensor',
                       exchange=exchange, res_gate=gate)
        assert all(head.out_channels == channels for ps in sga.P for head in ps)
        assert ('xchg_gain' in sga.state_dict()) == (exchange == 'guided')
    print("  [PASS] 교환·게이트 기본값: state_dict 동일·머리 채널·교환 gain 조건부 생성")


def test_xg_option_errors():
    cases = [dict(exchange='guided', offset_head='shared'),
             dict(res_gate='sensor_softmax', offset_head='shared'),
             dict(exchange='guided', guide='self'),
             dict(res_gate='sensor_softmax', pass_mode='values'),
             dict(exchange='guided', apply_indices=(1,)),
             dict(res_gate='sensor_softmax', apply_indices=(1,)),
             dict(exchange='invalid'), dict(res_gate='invalid')]
    for case in cases:
        kwargs = dict(guide='side', pass_mode='offsets', offset_head='per_sensor')
        kwargs.update(case)
        try:
            make_sga(2, kwargs.pop('guide'), kwargs.pop('pass_mode'), 16, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"잘못된 교환·게이트 옵션이 허용됐다: {case}")
    print("  [PASS] 교환·게이트 옵션 오류: 머리·안내·전달·센서 수·모르는 값 거부")


def test_xg_init_equivalence():
    n = 2
    enc, spm, xs = make_encoder(n=n), make_spm(n), inputs(n)
    enc.eval(); spm.eval()
    base = make_sga(n, 'side', 'offsets', enc.embed_dim,
                    offset_head='per_sensor').eval()
    randomize_U(base)
    _randomize_sensor_heads(base)
    enc.set_sga(base, 'inblock')
    with torch.no_grad():
        ref_out, ref_taps = run_encoder(enc, spm, xs, True)
    for exchange, gate in (('guided', 'none'), ('none', 'sensor_softmax'),
                           ('guided', 'sensor_softmax')):
        alt = make_sga(n, 'side', 'offsets', enc.embed_dim,
                       offset_head='per_sensor', exchange=exchange,
                       res_gate=gate).eval()
        with torch.no_grad():
            for name, value in alt.state_dict().items():
                if name.startswith('P.'):
                    value[:27].copy_(base.state_dict()[name])
                elif name != 'xchg_gain':
                    value.copy_(base.state_dict()[name])
        enc.set_sga(alt, 'inblock')
        with torch.no_grad():
            out, taps = run_encoder(enc, spm, xs, True)
        assert maxabs(ref_out, out) <= 1e-6 and taps_maxabs(ref_taps, taps) <= 1e-6, \
            f"초기 출력·탭 등가 실패: {exchange}/{gate}"
    print("  [PASS] 교환·게이트 초기 등가: 단독·병용 출력과 탭 1e-6 이내")


def test_gate_coupling():
    sga = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                   res_gate='sensor_softmax').eval()
    randomize_U(sga)
    _randomize_sensor_heads(sga)
    sga.stash_guidance = True
    X = torch.randn(1, 16, 8, 8)
    guide = _xg_guidance(2)
    with torch.no_grad():
        before = [sga.apply(X, s, k, guide) for k in range(4) for s in range(2)]
        for k in range(4):
            assert torch.allclose(sga._last_gate[0, k] + sga._last_gate[1, k],
                                  torch.full_like(sga._last_gate[0, k], 2), atol=1e-4)
            sga.P[1][k].bias[sga._ch_gate].add_(2)
        after = [sga.apply(X, 0, k, {'pj': guide['pj'], 'cache': {}})
                 for k in range(4)]
        assert any(not torch.allclose(before[2*k], after[k], atol=1e-6)
                   for k in range(4)), "다른 센서 게이트가 센서 0 에 영향이 없다"
        sga._gate_off = True
        off_before = sga.apply(X, 0, 0, {'pj': guide['pj'], 'cache': {}})
        sga.P[1][0].bias[sga._ch_gate].add_(10)
        off_after = sga.apply(X, 0, 0, {'pj': guide['pj'], 'cache': {}})
        assert torch.equal(off_before, off_after), "게이트 끄기 토글이 작동하지 않는다"
    print("  [PASS] 세기 게이트 결합: 센서 합 2·다른 센서 영향·끄기 토글")


def test_exchange_effect():
    sga = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                   exchange='guided').eval()
    randomize_U(sga); _randomize_sensor_heads(sga)
    sga.stash_guidance = True
    with torch.no_grad():
        sga.xchg_gain.fill_(0.8)
    X = torch.randn(1, 16, 8, 8)
    guide = _xg_guidance(2)
    changed = [list(sensor) for sensor in guide['src']]
    changed[1][0] = changed[1][0] + 4
    def apply(sensor, src):
        return sga.apply(X, sensor, 0, {'pj': guide['pj'], 'src': src, 'cache': {}})
    with torch.no_grad():
        base0, base1 = apply(0, guide['src']), apply(1, guide['src'])
        a, borrow = sga._last_route[1, 0]
        assert torch.allclose(a.sum(1), torch.ones_like(a[:, 0]), atol=1e-6)
        assert torch.isfinite(borrow).all()
        new0, new1 = apply(0, changed), apply(1, changed)
        assert not torch.allclose(base0, new0, atol=1e-6), "다른 센서 특징의 영향이 없다"
        assert torch.equal(base1, new1), "자기 src 를 읽었다"
        sga._xchg_off = True
        off = apply(0, guide['src'])
        assert torch.equal(off, apply(0, changed))
        sga._xchg_off = False
        assert torch.equal(off, apply(0, None)), "출처 없음에서 교환 항이 남았다"
    print("  [PASS] 값 교환: 다른 센서만 영향·출처 합 1·끄기/출처 없음")


def _xg_grad_case(exchange, gate):
    n = 3 if exchange != 'none' else 2
    sga = make_sga(n, 'side', 'offsets', 16, offset_head='per_sensor',
                   exchange=exchange, res_gate=gate)
    randomize_U(sga); _randomize_sensor_heads(sga)
    if exchange != 'none':
        with torch.no_grad():
            sga.xchg_gain.fill_(0.5)
    guide = _xg_guidance(n)
    X = [torch.randn(1, 16, 8, 8) for _ in range(n)]
    loss = sum(sga.apply(X[s], s, k, guide).square().mean()
               for k in range(4) for s in range(n))
    loss.backward()
    for name, param in sga.named_parameters():
        assert _nonzero_grad(param), f"교환·게이트 gradient 없음/0: {name}"


def test_exchange_detach_and_grad():
    _xg_grad_case('guided', 'none')
    print("  [PASS] 값 교환 gradient: gain·down·머리 포함 전 파라미터 grad≠0")


def test_xg_gate_gradient():
    _xg_grad_case('none', 'sensor_softmax')
    print("  [PASS] 세기 게이트 gradient: 전 파라미터 grad≠0")


def test_xg_autocast():
    sga = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                   exchange='guided', res_gate='sensor_softmax').eval()
    randomize_U(sga)
    with torch.no_grad(), torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        out = sga.apply(torch.randn(1, 16, 8, 8), 0, 0, _xg_guidance(2))
    assert torch.isfinite(out.float()).all(), "교환·게이트 autocast 결과에 NaN/Inf"
    print("  [PASS] 교환·게이트 autocast bf16: forward 유한")


def test_xg_stash():
    sga = make_sga(2, 'side', 'offsets', 16, offset_head='per_sensor',
                   exchange='guided', res_gate='sensor_softmax').eval()
    X = torch.randn(1, 16, 8, 8)
    def run():
        guide = _xg_guidance(2)
        for k in range(4):
            for s in range(2):
                sga.apply(X, s, k, guide)
    with torch.no_grad():
        run()
        assert sga._last_route is None and sga._last_gate is None
        sga.stash_guidance = True
        sga._reset_stash(); run()
        expected = {(s, k) for s in range(2) for k in range(4)}
        assert set(sga._last_route) == expected and set(sga._last_gate) == expected
    sga.train(); sga._reset_stash(); run()
    assert sga._last_route is None and sga._last_gate is None
    print("  [PASS] 교환·게이트 stash: 평가 선택 시 전 센서·지점, 기본·학습 시 없음")


def main():
    torch.set_num_threads(1)
    print("[SGA SMOKE]")
    test_off_equivalence()
    test_enabled_equivalence()
    test_U_random_effect()
    test_offset_zero_equivalence()
    test_gradient()
    test_sensor_isolation()
    test_hires_prior()
    test_stash()
    test_patch14_single_sensor()
    test_autocast_bf16()
    test_apply_default_equivalence()
    test_apply_partial()
    test_runtime_skip()
    test_side_private_partial()
    test_runtime_skip_point()
    test_head_default_equivalence()
    test_per_sensor_structure()
    test_per_sensor_init_equivalence()
    test_per_sensor_isolation()
    test_guide_weights()
    test_guidance_stash()
    test_per_sensor_gradient()
    test_head_option_errors()
    test_per_sensor_autocast()
    test_contrast_default_equivalence()
    test_contrast_values()
    test_contrast_detach()
    test_contrast_reaches_other_sensors()
    test_contrast_init_equivalence()
    test_contrast_gradient()
    test_contrast_option_errors()
    test_contrast_autocast()
    test_xg_default_equivalence()
    test_xg_option_errors()
    test_xg_init_equivalence()
    test_gate_coupling()
    test_exchange_effect()
    test_exchange_detach_and_grad()
    test_xg_gate_gradient()
    test_xg_autocast()
    test_xg_stash()
    test_rel_default_equivalence()
    test_rel_targets()
    test_rel_hybrid_target()
    test_rel_raw_input()
    test_rel_head_and_options()
    test_rel_exchange_gate()
    test_rel_grad_restore_autocast()
    test_guided_route_oracle()
    test_rel_model_integration()
    test_rel_hybrid_raw_model_integration()
    test_rel_model_option_errors()
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
