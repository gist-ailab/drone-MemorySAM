#!/usr/bin/env python3
"""[DRN-261229-01] DEPTH_TOKENS 스모크 — CPU, 2스레드, 1분 안쪽.

off 등가 · 켠 직후 등가 · gradient · 토글 · 비대상 센서 · 대조 팔 파라미터 수 · 잘못된 설정을 본다.

실행:
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=semseg/models/sam2:. \\
        python tools/smoke_depth_tokens.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODALS = ['img', 'lidar', 'event', 'radar']
_FAILS = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ::  {extra}" if extra else ""), flush=True)
    if not ok:
        _FAILS.append(name)


def _cfg(dt=None, taps=True):
    from tools.smoke_hires_adapter import _base_cfg, _hires_block, _taps_block
    cfg = _base_cfg(64)
    cfg['DATASET']['MODALS'] = list(MODALS)
    if taps:
        cfg['MODEL']['TAPS'] = _taps_block()
        cfg['MODEL']['HIRES_ADAPTER'] = _hires_block()
    if dt is not None:
        cfg['MODEL']['DEPTH_TOKENS'] = dt
    return cfg


def _build(cfg, seed=20261229):
    from semseg.models.reliadino.model import build_reliadino
    torch.manual_seed(seed)
    return build_reliadino(cfg, 6)


def _dt(blocks=(6, 12), modals=('lidar', 'event', 'radar'), enable=True):
    return {'ENABLE': enable, 'MODALS': list(modals), 'BLOCKS': list(blocks), 'RANK': 16}


def _logits(net, x):
    net.eval()
    with torch.no_grad():
        out = net([t.clone() for t in x], multimask_output=True)
    return out[0] if isinstance(out, (tuple, list)) else out


def _raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def main():
    torch.set_num_threads(2)
    print("[DEPTH-TOKENS SMOKE]")
    g = torch.Generator().manual_seed(0)
    x = [torch.randn(2, 3, 64, 64, generator=g) for _ in MODALS]
    # BLOCKS 는 작은 모델의 탭 번호에서 고른다(얕은 둘 / 마지막 하나를 두 번).
    base = _build(_cfg())
    tap = [i + 1 for i in base.encoder.tap_layers]
    shallow, last = tap[:2], [tap[-1], tap[-1]]
    sd0 = base.state_dict()
    off = _build(_cfg(_dt(shallow, enable=False)))
    sd1 = off.state_dict()
    check("a. ENABLE false = 키 없음 (state_dict 키·값 동일)",
          list(sd0) == list(sd1) and all(torch.equal(sd0[k], sd1[k]) for k in sd0))

    on = _build(_cfg(_dt(shallow)))
    sdo = on.state_dict()
    new = [k for k in sdo if k not in sd0]
    check("b1. 공통 파라미터 동일, 새 키는 depth_tokens.* 뿐",
          all(torch.equal(sd0[k], sdo[k]) for k in sd0)
          and bool(new) and all(k.startswith('depth_tokens.') for k in new), f"새 키 {len(new)}")
    y0 = _logits(base, x)
    d = float((_logits(on, x) - y0).abs().max())
    check("b2. 켠 직후 출력 = 끈 모델", d == 0.0, f"max|Δ|={d:.1e}")

    def grads():
        on.train()
        on.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        out = on([t.clone() for t in x], multimask_output=True)
        out = out[0] if isinstance(out, (tuple, list)) else out
        out.float().pow(2).mean().backward()
        return {k: (0.0 if p.grad is None else float(p.grad.abs().sum()))
                for k, p in on.depth_tokens.named_parameters()}
    gr = grads()
    ups = [v for k, v in gr.items() if k.startswith('up.') and k.endswith('weight')]
    check("c1. 0 초기화에서 모든 up weight 에 gradient", len(ups) == 6 and min(ups) > 0,
          f"min={min(ups):.2e}")
    with torch.no_grad():
        for m in on.depth_tokens.up.values():
            m.weight.normal_(0, 0.05)
    gr = grads()
    rest = [v for k, v in gr.items() if k.endswith('weight')]
    check("c2. up 이 0 이 아니면 ln·down 에도 gradient", min(rest) > 0, f"min={min(rest):.2e}")

    y1 = _logits(on, x)
    d_on = float((y1 - y0).abs().max())
    on.depth_tokens._skip = True
    d_skip = float((_logits(on, x) - y0).abs().max())
    on.depth_tokens._skip = False
    d_back = float((_logits(on, x) - y1).abs().max())
    check("d1. 값이 들어가면 출력이 바뀐다", d_on > 1e-4, f"max|Δ|={d_on:.2e}")
    check("d2. _skip = 끈 모델, 복원됨", d_skip == 0.0 and d_back == 0.0,
          f"skip {d_skip:.1e} back {d_back:.1e}")
    from tools.module_ablation import make_toggles
    T = make_toggles(on)
    check("d3. 토글 등록(켠 모델에만)",
          'depth_tokens_off' in T and 'depth_tokens_off' not in make_toggles(base))
    if 'depth_tokens_off' in T:
        restore = T['depth_tokens_off']()
        d_t = float((_logits(on, x) - y0).abs().max())
        restore()
        check("d4. 토글이 실제로 끄고 되돌린다", d_t == 0.0 and not on.depth_tokens._skip)

    # 비대상 센서(img)의 토큰은 그대로, 대상 센서는 바뀐다.
    seen = {}

    def rec(_m, args, out):
        seen[args[2]] = float((out - args[0]).abs().max())
    h = on.depth_tokens.register_forward_hook(rec)
    on.depth_tokens.stash = True
    _logits(on, x)
    h.remove()
    check("e. img 는 그대로, 희소 센서 셋은 바뀐다",
          seen.get(0) == 0.0 and all(seen.get(i, 0) > 0 for i in (1, 2, 3)), str(seen))
    st = on.depth_tokens.stats()
    check("e2. stats 가 세 센서의 유한한 비율·노름을 준다",
          sorted(st) == [1, 2, 3]
          and all(v['ratio'] > 0 and v['upnorm'] > 0 for v in st.values()))

    ctl = _build(_cfg(_dt(last)))
    check("f. 대조 팔(마지막 블록 두 번)과 파라미터 수 동일",
          ctl.depth_tokens.num_params() == on.depth_tokens.num_params(),
          f"{ctl.depth_tokens.num_params():,}")
    check("g1. 없는 센서 → ValueError", _raises(lambda: _build(_cfg(_dt(shallow, ('thermal',))))))
    check("g2. 탭에 없는 블록 → ValueError", _raises(lambda: _build(_cfg(_dt([99, 100])))))
    check("g3. 탭이 없는 모델 → ValueError", _raises(lambda: _build(_cfg(_dt(shallow), taps=False))))

    if _FAILS:
        print(f"FAIL {len(_FAILS)}건: {_FAILS}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
