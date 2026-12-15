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


def make_sga(n, guide, pass_mode, embed_dim, seed=2, apply_indices=None):
    torch.manual_seed(seed)
    return StructureGuidedAdapter(
        num_modalities=n, embed_dim=embed_dim, bottleneck_dim=SGA_DIM,
        struct_dim=SGA_SDIM, guide=guide, pass_mode=pass_mode, hires_dim=HDIM,
        modal_indices=tuple(range(n)), apply_indices=apply_indices)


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
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
