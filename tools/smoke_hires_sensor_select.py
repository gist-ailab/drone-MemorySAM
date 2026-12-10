#!/usr/bin/env python3
"""[HIRES_ADAPTER] SENSOR_SELECT 스모크 — CPU, 사전학습 가중치 없이, ~1분.

작은 HiResAdapter 를 직접 만들어 none|stem|tap|both 를 수동 계산과 대조한다
(smoke_hires_modals.py 방식). 모든 assert 통과 시 마지막에 'ALL PASS' 를 출력한다.

가정(ambiguity resolved):
  - 항목 6(MSDeformAttnTorch n_levels=3 레벨 격리)은 '레벨 value 가 0 이면 그 레벨 기여도
    0' 을 검증하기 위해 value_proj.bias 를 0 으로 둔다(입력 0 → value 0 이 되도록). 그래야
    '한 레벨 value 만 0 이 아닐 때 그 레벨로만 값이 나온다' 가 성립한다.

실행:
    CUDA_VISIBLE_DEVICES="" /home/jemo/anaconda3/envs/MMSS_SAM/bin/python \\
        tools/smoke_hires_sensor_select.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semseg.models.reliadino.hires_adapter import (  # noqa: E402
    HiResAdapter, MSDeformAttnTorch, _ms_deform_attn_core_pytorch)

NAMES4 = ['img', 'depth', 'event', 'lidar']


def make(sensor_select=None, modals=None, names=NAMES4, extra=1):
    kw = dict(fpn_dim=8, num_taps=4, num_modalities=len(names), tap_in_dim=8,
              dim=8, stem_dim=8, n_heads=2, n_points=2, extra_extractors=extra,
              norm='gn', modal_names=names, modals=modals)
    if sensor_select is not None:
        kw['sensor_select'] = sensor_select
    return HiResAdapter(**kw)


def inputs(names=NAMES4, S=64):
    g = torch.Generator().manual_seed(1234)
    xs = [torch.randn(1, 3, S, S, generator=g) for _ in names]
    taps = [[torch.randn(1, 8, 2, 2, generator=g) for _ in range(4)] for _ in names]
    return xs, taps


def sum_taps(adapter, taps):
    acc = None
    for i in adapter.modal_indices:
        pj = adapter.project_sensor_taps(i, taps[i])
        acc = pj if acc is None else [a + b for a, b in zip(acc, pj)]
    return acc


def sep_taps(adapter, taps):
    slots = [[] for _ in range(4)]
    for i in adapter.modal_indices:
        pj = adapter.project_sensor_taps(i, taps[i])
        for k in range(4):
            slots[k].append(pj[k])
    return slots


def all_extractors(adapter):
    for blk in adapter.interactions:
        yield blk.extractor
        if blk.extra_extractors is not None:
            for ex in blk.extra_extractors:
                yield ex


def test_none():
    xs, taps = inputs()
    torch.manual_seed(0)
    a_def = make(None)
    torch.manual_seed(0)
    a_none = make('none')
    assert set(a_def.state_dict()) == set(a_none.state_dict()), \
        "none state_dict 키가 옵션 미지정 어댑터와 다르다"
    a_none.load_state_dict(a_def.state_dict())
    a_def.eval(); a_none.eval()
    with torch.no_grad():
        o_def = a_def(xs, sum_taps(a_def, taps))
        o_none = a_none(xs, sum_taps(a_none, taps))
    assert all(torch.equal(u, v) for u, v in zip(o_def, o_none)), \
        "none 출력이 옵션 미지정과 다르다"
    print("  [PASS] none: state_dict 키·출력이 옵션 미지정 어댑터와 동일")


def test_stem():
    xs, taps = inputs()
    torch.manual_seed(0)
    a_none = make('none')
    torch.manual_seed(0)
    a_stem = make('stem')
    assert a_stem.spm.sel is not None, "stem 인데 sel conv 미생성"
    missing, unexpected = a_stem.load_state_dict(a_none.state_dict(), strict=False)
    assert all('spm.sel' in k for k in missing), f"예상 밖 missing 키: {missing}"
    assert not unexpected, f"예상 밖 unexpected 키: {unexpected}"
    a_none.eval(); a_stem.eval()
    with torch.no_grad():
        o_none = a_none(xs, sum_taps(a_none, taps))
        o_stem = a_stem(xs, sum_taps(a_stem, taps))
    md = max((u - v).abs().max().item() for u, v in zip(o_none, o_stem))
    assert md < 1e-5, f"stem(0-init) 출력이 none 과 다르다 (max|Δ|={md:.3e})"
    with torch.no_grad():
        for conv in a_stem.spm.sel:
            conv.weight.normal_()
            conv.bias.normal_()
        o_stem2 = a_stem(xs, sum_taps(a_stem, taps))
    assert any(not torch.equal(u, v) for u, v in zip(o_none, o_stem2)), \
        "sel 에 임의 값을 넣어도 출력이 그대로다"
    print(f"  [PASS] stem: 0-init 출력=none (max|Δ|={md:.3e}), sel 변경 시 출력 변화")


def test_tap():
    xs, taps = inputs()
    torch.manual_seed(0)
    a_none = make('none')
    torch.manual_seed(0)
    a_tap = make('tap')
    a_none.eval()
    with torch.no_grad():
        o_none = a_none(xs, sum_taps(a_none, taps))
    a_tap.eval()
    with torch.no_grad():
        o_tap = a_tap(xs, sep_taps(a_tap, taps))
    assert all(u.shape == v.shape for u, v in zip(o_none, o_tap)), \
        "tap 출력 shape 가 none 과 다르다"
    # backward: 모든 extractor 의 attention_weights·sampling_offsets grad 가 0 이 아니다
    a_tap.train()
    a_tap.zero_grad(set_to_none=True)
    out = a_tap(xs, sep_taps(a_tap, taps))
    out[0].sum().backward()
    for ei, ex in enumerate(all_extractors(a_tap)):
        for name, mod in (('attention_weights', ex.attn.attention_weights),
                          ('sampling_offsets', ex.attn.sampling_offsets)):
            hit = any(p.grad is not None and torch.count_nonzero(p.grad) > 0
                      for p in mod.parameters())
            assert hit, f"extractor {ei} {name} grad 가 없거나 전부 0"
    # 한 센서의 탭을 0 으로 바꾸면 출력이 달라진다
    a_tap.eval()
    zero_idx = a_tap.modal_indices[0]
    taps_z = [[t.clone() for t in s] for s in taps]
    taps_z[zero_idx] = [torch.zeros_like(t) for t in taps_z[zero_idx]]
    with torch.no_grad():
        o1 = a_tap(xs, sep_taps(a_tap, taps))
        o2 = a_tap(xs, sep_taps(a_tap, taps_z))
    assert any(not torch.equal(u, v) for u, v in zip(o1, o2)), \
        "한 센서 탭을 0 으로 해도 출력이 그대로다"
    print("  [PASS] tap: shape=none, 전 extractor attn/offset grad≠0, 센서 0화 시 변화")


def test_both():
    # (a) 4 센서 중 MODALS 로 2개
    xs, taps = inputs()
    a = make('both', modals=['img', 'event']).train()
    assert a.modal_indices == (0, 2)
    a.zero_grad(set_to_none=True)
    a(xs, sep_taps(a, taps))[0].sum().backward()
    # (b) 센서 1개
    a1 = make('both', modals=['img']).train()
    assert a1.modal_indices == (0,)
    a1.zero_grad(set_to_none=True)
    a1(xs, sep_taps(a1, taps))[0].sum().backward()
    # (c) 센서 4개 전부
    a4 = make('both').train()
    a4.zero_grad(set_to_none=True)
    a4(xs, sep_taps(a4, taps))[0].sum().backward()
    print("  [PASS] both: MODALS 2개 / 1개 / 4개 모두 forward·backward")


def test_stash():
    xs, taps = inputs()
    a = make('both', modals=['img', 'event'])
    n = len(a.modal_indices)
    n_ext = sum(1 for _ in all_extractors(a))
    # eval: 둘 다 채워지고 센서 축 합 1
    a.eval()
    with torch.no_grad():
        a(xs, sep_taps(a, taps))
    assert a._last_stem_sel is not None and len(a._last_stem_sel) == 4
    for w in a._last_stem_sel:
        assert w.shape[1] == n
        s = w.sum(dim=1)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-5), "stem_sel 센서 축 합≠1"
    assert a._last_tap_attn is not None
    assert tuple(a._last_tap_attn.shape) == (n_ext, 1, n), \
        f"tap_attn shape={tuple(a._last_tap_attn.shape)} 기대 {(n_ext, 1, n)}"
    s = a._last_tap_attn.sum(dim=2)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5), "tap_attn 센서 축 합≠1"
    # train: 둘 다 채우지 않는다
    a.train()
    a(xs, sep_taps(a, taps))[0].sum().backward()
    assert a._last_stem_sel is None and a._last_tap_attn is None, \
        "학습 모드에서 stash 가 채워졌다"
    print(f"  [PASS] stash: eval 에서 stem_sel/tap_attn 센서 축 합 1 "
          f"(n_ext={n_ext}, n={n}), train 에서 둘 다 None")


def test_msda_level_isolation():
    torch.manual_seed(3)
    D, H, P, nl = 8, 2, 2, 3
    m = MSDeformAttnTorch(d_model=D, n_levels=nl, n_heads=H, n_points=P, ratio=1.0).eval()
    with torch.no_grad():
        m.value_proj.bias.zero_()                 # 입력 0 → value 0 (레벨 기여 격리)
    N, Lq = 1, 5
    h, w = 2, 3
    shapes = [(h, w)] * nl
    Lv = h * w * nl
    query = torch.randn(N, Lq, D)
    ref = torch.rand(N, Lq, nl, 2)                 # 쿼리별 임의 기준점(레벨마다 동일 불요)
    value = torch.zeros(N, Lv, D)
    value[:, :h * w] = torch.randn(N, h * w, D)    # 레벨 0 만 비영(非零)
    with torch.no_grad():
        out = m(query, ref, value, shapes)
        # 수동: 다른 레벨 attention 을 0 으로 고정하고 core 재계산
        val = m.value_proj(value).view(N, Lv, H, D // H)
        off = m.sampling_offsets(query).view(N, Lq, H, nl, P, 2)
        attn = F.softmax(m.attention_weights(query).view(N, Lq, H, nl * P), -1).view(
            N, Lq, H, nl, P)
        attn_masked = attn.clone()
        attn_masked[:, :, :, 1:, :] = 0.0
        normalizer = torch.as_tensor([[w, h]] * nl, dtype=query.dtype)
        loc = ref[:, :, None, :, None, :] + off / normalizer[None, None, None, :, None, :]
        manual = m.output_proj(_ms_deform_attn_core_pytorch(val, shapes, loc, attn_masked))
    md = (out - manual).abs().max().item()
    assert md < 1e-5, f"레벨 0 격리 불일치 (max|Δ|={md:.3e})"
    print(f"  [PASS] MSDeformAttn n_levels=3: 레벨 0 value 만 비영 → 레벨 0 만 기여 "
          f"(max|Δ|={md:.3e})")


def main():
    torch.set_num_threads(1)
    print("[HIRES SENSOR_SELECT SMOKE]")
    test_none()
    test_stem()
    test_tap()
    test_both()
    test_stash()
    test_msda_level_isolation()
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
