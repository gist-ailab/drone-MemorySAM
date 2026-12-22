#!/usr/bin/env python3
"""[DRN-261222-02] 희소 센서 입력 진단 스모크 — CPU, 사전학습 없이, 3분 이내.

세 축을 모두 assert 한 뒤 'ALL PASS' 를 출력한다(실패 시 0 아닌 종료 코드):
  A: 축소 플래그(semseg.augmentations_mm) — off 등가·RNG 불변·정규화 축소·옵션 오류.
  B: 희소 주입 모듈(FrozenViTEncoder + SparseSensorInjector) — 켠 직후 등가·효과·
     gradient·_sparse_skip.
  C: 모델 통합(build_reliadino) — off state_dict 등가·on 키 접두어·단일 센서 forward/backward.
  D: 새 config 6개가 원본 대비 허용된 키만 다르다.

실행:
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=semseg/models/sam2:. \\
        /home/jemo/anaconda3/envs/MMSS_SAM/bin/python tools/smoke_sparse_inject.py
"""
from __future__ import annotations

import math
import random
from pathlib import Path
import sys

import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semseg.augmentations_mm import (  # noqa: E402
    get_train_augmentation, get_val_augmentation, Normalize)
from semseg.models.reliadino.encoder import FrozenViTEncoder          # noqa: E402
from semseg.models.reliadino.sparse_inject import SparseSensorInjector  # noqa: E402

BIL = TF.InterpolationMode.BILINEAR
NEA = TF.InterpolationMode.NEAREST


# ── 공통 ──────────────────────────────────────────────────────────────────
def _nonzero_grad(p):
    return p.grad is not None and torch.count_nonzero(p.grad) > 0


def maxabs(a, b):
    return max((u - v).abs().max().item() for u, v in zip(a, b))


def sparse_lidar(C, H, W, density=0.06, val=0.5 * 255.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(1, H, W, generator=g) < density).float()
    return (m * val).expand(C, H, W).contiguous()


# ── A: 축소 플래그 ───────────────────────────────────────────────────────
def _manual_two_stage(sample, size):
    """이번 변경 전 알고리즘(Resize 두 단계 bilinear) + Normalize 기본값 직접 구현."""
    s = {k: v.clone() for k, v in sample.items()}
    H, W = s['img'].shape[1:]
    sf = size[0] / min(H, W)
    nH, nW = round(H * sf), round(W * sf)
    for k, v in list(s.items()):
        s[k] = TF.resize(v, (nH, nW), NEA if k == 'mask' else BIL)
    aH, aW = int(math.ceil(nH / 32)) * 32, int(math.ceil(nW / 32)) * 32
    for k, v in list(s.items()):
        s[k] = TF.resize(v, (aH, aW), NEA if k == 'mask' else BIL)
    return Normalize()(s)


def _sample(H=400, W=600, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        'img': torch.randint(0, 256, (3, H, W), generator=g).float(),
        'lidar': sparse_lidar(3, H, W, seed=seed + 1),
        'mask': torch.randint(0, 6, (1, H, W), generator=g).float(),
    }


def test_A1_off_equivalence():
    size = [256, 256]
    ref = _manual_two_stage(_sample(), size)
    out = get_val_augmentation(size, dataset_cfg={'NAME': 'MUSES'})(_sample())
    assert set(ref) == set(out)
    for k in ref:
        assert torch.equal(ref[k], out[k]), f"A1: '{k}' 가 기준과 다르다"
    print("  [PASS] A1 off 등가: SPARSE_RESAMPLE 없음 = 두 단계 bilinear 기준과 모든 키 동일")


def test_A2_rng_invariance():
    size = [128, 128]
    off_cfg = {'NAME': 'MUSES'}
    on_cfg = {'NAME': 'MUSES', 'SPARSE_RESAMPLE': 'normalized',
              'SPARSE_KEYS': ['lidar', 'event', 'radar']}
    aug_off = get_train_augmentation(size, seg_fill=255, dataset_cfg=off_cfg)
    aug_on = get_train_augmentation(size, seg_fill=255, dataset_cfg=on_cfg)

    def run(aug):
        random.seed(7); torch.manual_seed(7)
        return aug(_sample(H=200, W=260))

    o, n = run(aug_off), run(aug_on)
    assert torch.equal(o['img'], n['img']), "A2: img 가 플래그로 바뀌었다(RNG 소비 차이)"
    assert torch.equal(o['mask'], n['mask']), "A2: mask 가 플래그로 바뀌었다"
    assert not torch.equal(o['lidar'], n['lidar']), "A2: lidar 가 정규화 축소로 바뀌지 않았다"
    print("  [PASS] A2 RNG 불변: 같은 시드에서 img·mask 동일, lidar 만 변화")


def test_A3_normalized_preserves_value():
    size = [256, 256]
    val = 0.5 * 255.0
    samp = {'img': torch.randint(0, 256, (3, 400, 600)).float(),
            'lidar': sparse_lidar(3, 400, 600, density=0.06, val=val, seed=3),
            'mask': torch.zeros(1, 400, 600)}
    on = get_val_augmentation(size, dataset_cfg={
        'NAME': 'MUSES', 'SPARSE_RESAMPLE': 'normalized',
        'SPARSE_KEYS': ['lidar']})({k: v.clone() for k, v in samp.items()})
    nz = on['lidar'][on['lidar'].abs() > 1e-6]
    assert nz.numel() > 0, "A3: 정규화 축소 후 0 이 아닌 화소가 없다"
    assert (nz - 0.5).abs().max().item() < 1e-3, \
        f"A3: 정규화 축소 뒤 0 아닌 화소가 0.5 가 아니다 (max|Δ|={ (nz-0.5).abs().max().item():.3e })"
    off = get_val_augmentation(size, dataset_cfg={'NAME': 'MUSES'})(
        {k: v.clone() for k, v in samp.items()})
    nz_off = off['lidar'][off['lidar'].abs() > 1e-6]
    med = nz_off.median().item()
    assert med < 0.3, f"A3: bilinear 축소 0 아닌 화소 중앙값이 0.3 미만이 아니다 ({med:.3f})"
    print(f"  [PASS] A3 질량 보존: normalized 0아닌화소=0.5±1e-3, bilinear 중앙값={med:.3f}<0.3")


def test_A4_option_errors():
    try:
        get_val_augmentation([256, 256], dataset_cfg={'SPARSE_RESAMPLE': 'bogus'})
        raise AssertionError("A4: SPARSE_RESAMPLE 'bogus' 를 허용했다")
    except ValueError:
        pass
    try:
        get_val_augmentation([256, 256], dataset_cfg={
            'SPARSE_RESAMPLE': 'normalized', 'SPARSE_KEYS': ['img']})
        raise AssertionError("A4: SPARSE_KEYS ['img'] 를 허용했다")
    except ValueError:
        pass
    print("  [PASS] A4 옵션 오류: SPARSE_RESAMPLE 'bogus'·SPARSE_KEYS ['img'] 거부")


# ── B: 희소 주입 모듈 ─────────────────────────────────────────────────────
TAPS = [3, 6, 9, 12]


def make_encoder(n=2, seed=0):
    torch.manual_seed(seed)
    return FrozenViTEncoder(
        backbone='vit_tiny_patch16_224', fallback='', pretrained=False,
        img_size=128, num_modalities=n, lora_r=2, tap_layers=list(TAPS))


def enc_inputs(n, seed=1234):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, 3, 128, 128, generator=g) for _ in range(n)]


def run_fwd(enc, xs):
    outs, taps = [], []
    for i, x in enumerate(xs):
        outs.append(enc(x, i))
        taps.append([t.clone() for t in enc.last_taps])
    return outs, taps


def _attach(enc, n):
    torch.manual_seed(99)
    inj = SparseSensorInjector(enc.embed_dim, modal_indices=[0], slots=[0, 1, 2])
    enc.set_sparse_inject(inj, [0, 1, 2])
    return inj


def test_B1_gamma0_equivalence():
    n = 2
    xs = enc_inputs(n)
    a, b = make_encoder(n, seed=0), make_encoder(n, seed=0)
    _attach(b, n)
    a.eval(); b.eval()
    with torch.no_grad():
        oa, ta = run_fwd(a, xs)
        ob, tb = run_fwd(b, xs)
    assert maxabs(oa, ob) == 0.0, "B1: gamma=0 인데 최종 맵이 다르다"
    for i in range(n):
        assert maxabs(ta[i], tb[i]) == 0.0, f"B1: gamma=0 인데 센서 {i} 탭이 다르다"
    print("  [PASS] B1 gamma=0 등가: 센서 0·1 최종 맵·탭이 주입기 없음과 동일")


def test_B2_gamma_effect():
    n = 2
    xs = enc_inputs(n)
    a, b = make_encoder(n, seed=0), make_encoder(n, seed=0)
    inj = _attach(b, n)
    a.eval(); b.eval()
    with torch.no_grad():
        for g in inj.gammas.values():
            g.normal_(std=0.5)
        oa, _ = run_fwd(a, xs)
        ob, _ = run_fwd(b, xs)
    assert (oa[0] - ob[0]).abs().max().item() > 1e-5, "B2: gamma≠0 인데 센서 0 출력이 그대로"
    assert (oa[1] - ob[1]).abs().max().item() == 0.0, "B2: 센서 1(미적용) 출력이 바뀌었다"
    print("  [PASS] B2 gamma 효과: 센서 0 출력 변화, 센서 1 출력 불변")


def test_B3_gradient():
    n = 2
    xs = enc_inputs(n)
    b = make_encoder(n, seed=0)
    inj = _attach(b, n)
    with torch.no_grad():
        for g in inj.gammas.values():
            g.normal_(std=0.5)
    b.train()
    b.zero_grad(set_to_none=True)
    b(xs[0], 0).sum().backward()
    enc0 = inj.encoders['0']
    assert _nonzero_grad(enc0.point.weight), "B3: point conv grad 없음/0"
    assert any(_nonzero_grad(m.weight) for m in enc0.body if hasattr(m, 'weight')), \
        "B3: body conv grad 없음/0"
    assert any(_nonzero_grad(p) for p in inj.projs.parameters()), "B3: projs grad 없음/0"
    assert any(_nonzero_grad(p) for p in inj.gammas.values()), "B3: gammas grad 없음/0"
    print("  [PASS] B3 gradient: point·body·projs·gammas 모두 grad≠0")


def test_B4_sparse_skip():
    n = 2
    xs = enc_inputs(n)
    a, b = make_encoder(n, seed=0), make_encoder(n, seed=0)
    inj = _attach(b, n)
    with torch.no_grad():
        for g in inj.gammas.values():
            g.normal_(std=0.5)
    b._sparse_skip = True
    a.eval(); b.eval()
    with torch.no_grad():
        oa, ta = run_fwd(a, xs)
        ob, tb = run_fwd(b, xs)
    assert maxabs(oa, ob) == 0.0, "B4: _sparse_skip 인데 출력이 주입기 없음과 다르다"
    for i in range(n):
        assert maxabs(ta[i], tb[i]) == 0.0, f"B4: _sparse_skip 인데 센서 {i} 탭이 다르다"
    print("  [PASS] B4 _sparse_skip: gamma≠0 이어도 주입 없는 인코더와 동일")


# ── C: 모델 통합 ─────────────────────────────────────────────────────────
def _model_cfg(modals, inject=None):
    from tools.smoke_hires_adapter import _base_cfg, _taps_block
    cfg = _base_cfg(64)
    cfg['DATASET']['MODALS'] = list(modals)
    cfg['MODEL']['TAPS'] = _taps_block()
    if inject is not None:
        cfg['MODEL']['SPARSE_INJECT'] = inject
    return cfg


def _build(cfg):
    from semseg.models.reliadino.model import build_reliadino
    return build_reliadino(cfg, 6)


def test_C1_off_equivalence():
    modals = ['img', 'depth', 'event', 'lidar']
    torch.manual_seed(20261222)
    m_absent = _build(_model_cfg(modals))
    torch.manual_seed(20261222)
    m_false = _build(_model_cfg(modals, inject={'ENABLE': False}))
    sa, sf = m_absent.state_dict(), m_false.state_dict()
    assert set(sa) == set(sf), "C1: ENABLE false 가 state_dict 키를 바꿨다"
    xs = [torch.randn(1, 3, 64, 64) for _ in modals]
    m_absent.eval(); m_false.eval()
    with torch.no_grad():
        oa = m_absent(xs, True)[0]
        of = m_false(xs, True)[0]
    assert torch.equal(oa, of), "C1: ENABLE false 출력이 absent 와 다르다"
    print("  [PASS] C1 off 등가: SPARSE_INJECT 없음 = ENABLE false (state_dict 키·출력 동일)")


def test_C2_on_keys_and_errors():
    modals = ['img', 'depth', 'event', 'lidar']
    base = _build(_model_cfg(modals)).state_dict()
    on = _build(_model_cfg(modals, inject={
        'ENABLE': True, 'MODALS': ['img'], 'BLOCKS': [3, 6]})).state_dict()
    extra = set(on) - set(base)
    assert extra, "C2: ENABLE true 가 새 파라미터를 만들지 않았다"
    assert all(k.startswith('encoder.sparse_inject.') for k in extra), \
        f"C2: 늘어난 키가 encoder.sparse_inject. 로 시작하지 않는다: {sorted(extra)[:3]}"
    try:
        _build(_model_cfg(modals, inject={
            'ENABLE': True, 'MODALS': ['img'], 'BLOCKS': [4]}))
        raise AssertionError("C2: 탭에 없는 블록 4 를 허용했다")
    except ValueError:
        pass
    print("  [PASS] C2 on: 새 키 전부 encoder.sparse_inject.* · 탭 밖 블록 ValueError")


def test_C3_single_sensor():
    cfg = _model_cfg(['lidar'], inject={
        'ENABLE': True, 'MODALS': ['lidar'], 'BLOCKS': [3, 6],
        'HIDDEN': 32, 'ENC_DIM': 256})
    net = _build(cfg).train()
    x = [sparse_lidar(3, 64, 64, seed=5).unsqueeze(0)]
    gt = torch.zeros(1, 64, 64, dtype=torch.long)
    out = net(x, True, gt_mask=gt)
    logits = out[0]
    assert torch.isfinite(logits).all(), "C3: 단일 센서 forward 로짓에 NaN/Inf"
    loss = logits.float().sum()
    loss.backward()
    assert torch.isfinite(loss), "C3: 손실이 유한하지 않다"
    inj = net.encoder.sparse_inject
    assert any(_nonzero_grad(p) for p in inj.parameters()), "C3: 주입기 grad 전무"
    print("  [PASS] C3 단일 센서(lidar): forward·backward 유한, 주입기 grad≠0")


# ── D: config 6개 ────────────────────────────────────────────────────────
def _flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, p + "." + str(k) if p else str(k)))
    else:
        out[p] = d
    return out


def test_D1_configs():
    import yaml
    cdir = ROOT / "configs"
    base = _flat(yaml.safe_load(
        (cdir / "amphibious-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_768.yaml").read_text()))
    allowed_common = {'DATASET.MODALS', 'SAVE_DIR'}
    sr_keys = {'DATASET.SPARSE_RESAMPLE', 'DATASET.SPARSE_KEYS'}
    inj_keys = {'MODEL.SPARSE_INJECT.ENABLE', 'MODEL.SPARSE_INJECT.MODALS',
                'MODEL.SPARSE_INJECT.BLOCKS', 'MODEL.SPARSE_INJECT.HIDDEN',
                'MODEL.SPARSE_INJECT.ENC_DIM'}
    dd_keys = {'DATASET.ROOT', 'TEST.FILE'}
    for srv in ('amphibious', 'dronedemo'):
        for suf in ('', 'SR', 'SRinj'):
            fn = cdir / f"{srv}-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepass{suf}_s2_768.yaml"
            cur = _flat(yaml.safe_load(fn.read_text()))
            diff = {k for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
            allowed = set(allowed_common)
            if suf in ('SR', 'SRinj'):
                allowed |= sr_keys
            if suf == 'SRinj':
                allowed |= inj_keys
            if srv == 'dronedemo':
                allowed |= dd_keys
            assert diff <= allowed, f"D1: {fn.name} 가 허용 밖 키를 바꿨다: {diff - allowed}"
            assert 'DATASET.MODALS' in diff and cur['DATASET.MODALS'] == ['lidar']
    print("  [PASS] D1 config 6개: 허용된 키만 다르다(MODALS/SAVE_DIR/SR/inj/dronedemo 경로)")


def main():
    torch.set_num_threads(1)
    print("[SPARSE-INJECT SMOKE]")
    test_A1_off_equivalence()
    test_A2_rng_invariance()
    test_A3_normalized_preserves_value()
    test_A4_option_errors()
    test_B1_gamma0_equivalence()
    test_B2_gamma_effect()
    test_B3_gradient()
    test_B4_sparse_skip()
    test_C1_off_equivalence()
    test_C2_on_keys_and_errors()
    test_C3_single_sensor()
    test_D1_configs()
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
