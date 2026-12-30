#!/usr/bin/env python3
"""[DRN-261228-02] SPARSE_SPLAT 스모크 — CPU, 2스레드, 90초 이내.

두 묶음을 검사한 뒤 'ALL PASS' 를 출력한다(실패 시 종료 코드 1):
  M: SparseSplat 모듈 단위(0입력·off 계약·argmin·평균·단일점·초기 등가·grad·
     autocast·비대상 통과).
  W: 모델 배선(build_reliadino) — off 등가·LEARN false 동결·LEARN true 키 접두어·
     APPLY 경로·0입력 등가·학습 한 스텝 grad.

실행:
    conda activate MMSS_SAM
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=semseg/models/sam2:. \\
        python tools/smoke_sparse_splat.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from semseg.models.reliadino.sparse_splat import SparseSplat  # noqa: E402

_FAILS = []


def check(name, ok, extra=""):
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  ::  {extra}" if extra else ""))
    if not ok:
        _FAILS.append(name)


# ── 입력 생성 헬퍼 ─────────────────────────────────────────────────────────
def unique_key_sparse(H, W, density=0.05, max_key=0.1, seed=0):
    """희소 지도 (1,3,H,W). 유효 점마다 key(채널0)는 0.005 간격의 서로 다른 값,
    나머지 두 채널은 그 점 고유의 nonzero 값. 유효 점이 max_key/0.005 개를 넘지
    않게 density·H·W 를 고른다(창 안 argmin 이 일의적이도록 gap≥0.005)."""
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(H, W, generator=g) < density)
    coords = mask.nonzero(as_tuple=False)
    n = coords.shape[0]
    assert n >= 1, "유효 점이 없다"
    assert n * 0.005 < max_key, f"유효 점 {n} 개가 많아 key 간격을 못 지킨다"
    perm = torch.randperm(n, generator=g)
    x = torch.zeros(1, 3, H, W)
    for rank, idx in enumerate(perm.tolist()):
        r, c = coords[idx].tolist()
        key = 0.005 * (rank + 1)
        x[0, 0, r, c] = key
        x[0, 1, r, c] = key + 0.2
        x[0, 2, r, c] = key + 0.4
    return x


def sparse_lidar(C, H, W, density=0.06, val=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(1, H, W, generator=g) < density).float()
    return (m * val).expand(C, H, W).contiguous()


def brute_argmin(x, K, key_ch=0):
    """큰 β·균일 창 기준: 화소마다 K×K 창의 유효 점 중 key 최소인 점의 세 채널."""
    _, C, H, W = x.shape
    p = K // 2
    out = torch.zeros_like(x)
    valid = (x.abs().amax(1) > 1e-6)[0]           # (H,W)
    for r in range(H):
        for c in range(W):
            best_key, best = None, None
            for dr in range(-p, p + 1):
                for dc in range(-p, p + 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and valid[rr, cc]:
                        k = float(x[0, key_ch, rr, cc])
                        if best_key is None or k < best_key:
                            best_key, best = k, (rr, cc)
            if best is not None:
                out[0, :, r, c] = x[0, :, best[0], best[1]]
    return out


def brute_avg(x, K):
    """β=0·균일 창 기준: 화소마다 K×K 창 유효 점의 채널별 평균."""
    _, C, H, W = x.shape
    p = K // 2
    out = torch.zeros_like(x)
    valid = (x.abs().amax(1) > 1e-6)[0]
    for r in range(H):
        for c in range(W):
            acc = torch.zeros(C)
            cnt = 0
            for dr in range(-p, p + 1):
                for dc in range(-p, p + 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and valid[rr, cc]:
                        acc += x[0, :, rr, cc]
                        cnt += 1
            if cnt > 0:
                out[0, :, r, c] = acc / cnt
    return out


# ── M: 모듈 단위 ───────────────────────────────────────────────────────────
def test_M1_zero_input():
    ok = True
    for learn in (True, False):
        m = SparseSplat([0], kernel=5, learn=learn)
        z = torch.zeros(1, 3, 12, 12)
        out = m([z])[0]
        ok = ok and bool(torch.count_nonzero(out) == 0)
    check("M1 모두 0 입력 → 출력 0 (learn True·False)", ok)


def test_M2_learn_false_no_params():
    m = SparseSplat([0, 1], kernel=5, learn=False)
    nsd = len(m.state_dict())
    npar = sum(1 for _ in m.parameters())
    check("M2 learn=False → state_dict 비어 있음·parameters 없음", nsd == 0 and npar == 0,
          f"state_dict={nsd} params={npar}")


def test_M3_big_beta_argmin():
    ok = True
    detail = []
    for K in (3, 5, 7):
        x = unique_key_sparse(12, 12, density=0.05, max_key=0.12, seed=10 + K)
        m = SparseSplat([0], kernel=K, key_ch=0, beta_init=5000.0,
                        learn=True, beta_max=6000.0)
        m.eval()
        with torch.no_grad():
            out = m([x])[0]
        ref = brute_argmin(x, K, key_ch=0)
        d = (out - ref).abs().max().item()
        detail.append(f"K{K}:{d:.1e}")
        ok = ok and d < 1e-4
    check("M3 큰 β·균일 창 → argmin 기준과 |Δ|<1e-4 (K=3,5,7)", ok, " ".join(detail))


def test_M4_zero_beta_avg():
    ok = True
    detail = []
    for K in (3, 5):
        x = unique_key_sparse(12, 12, density=0.06, max_key=0.12, seed=20 + K)
        m = SparseSplat([0], kernel=K, key_ch=0, beta_init=0.0, learn=False)
        out = m([x])[0]
        ref = brute_avg(x, K)
        d = (out - ref).abs().max().item()
        detail.append(f"K{K}:{d:.1e}")
        ok = ok and d < 1e-5
    check("M4 β=0·균일 창 → 창 안 유효 점 평균과 |Δ|<1e-5", ok, " ".join(detail))


def test_M5_single_point():
    K = 5
    x = torch.zeros(1, 3, 15, 15)
    x[0, :, 7, 7] = torch.tensor([0.05, 0.3, 0.7])
    m = SparseSplat([0], kernel=K, beta_init=300.0, learn=False)
    out = m([x])[0]
    nz = (out.abs().amax(1) > 1e-9)[0]
    footprint = int(nz.sum())
    p = K // 2
    region = out[0, :, 7 - p:7 + p + 1, 7 - p:7 + p + 1]
    val_ok = torch.allclose(region, x[0, :, 7, 7].view(3, 1, 1).expand_as(region), atol=1e-6)
    check("M5 점 하나 → 발자국 K×K 이고 값이 그 점과 같다",
          footprint == K * K and val_ok, f"footprint={footprint} (기대 {K*K})")


def test_M6_learn_init_equals_false():
    x = unique_key_sparse(12, 12, density=0.06, max_key=0.12, seed=30)
    a = SparseSplat([0], kernel=5, beta_init=300.0, learn=True)
    b = SparseSplat([0], kernel=5, beta_init=300.0, learn=False)
    a.eval()
    with torch.no_grad():
        oa = a([x])[0]
        ob = b([x])[0]
    d = (oa - ob).abs().max().item()
    check("M6 learn=True 초기 출력 == learn=False (같은 kernel·beta_init)", d < 1e-6,
          f"|Δ|={d:.1e}")


def test_M7_grad():
    torch.manual_seed(7)
    x = torch.rand(1, 3, 16, 16)
    x = x * (torch.rand(1, 1, 16, 16) < 0.5).float()      # 유효 ~50%, key 다양
    m = SparseSplat([0], kernel=5, key_ch=0, beta_init=50.0, learn=True)
    m.train()
    out = m([x])[0]
    target = torch.rand_like(out)
    (out * target).sum().backward()
    lb = m.log_beta['0'].grad
    kl = m.kernel_logit['0'].grad
    sc = m.score['0'][-1].weight.grad
    ok = all(g is not None and torch.isfinite(g).all() and torch.count_nonzero(g) > 0
             for g in (lb, kl, sc))
    check("M7 grad: log_beta·kernel_logit·score 마지막 conv 모두 유한·≠0", ok)


def test_M8_autocast():
    x = sparse_lidar(3, 16, 16, seed=8).unsqueeze(0)
    m = SparseSplat([0], kernel=5, learn=True)
    m.eval()
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        out = m([x])[0]
    check("M8 autocast(bf16) 안에서 출력 dtype=입력·유한",
          out.dtype == x.dtype and torch.isfinite(out).all(), f"dtype={out.dtype}")


def test_M9_passthrough():
    x0 = sparse_lidar(3, 10, 10, seed=1).unsqueeze(0)
    x1 = sparse_lidar(3, 10, 10, seed=2).unsqueeze(0)
    m = SparseSplat([1], kernel=5, learn=True)   # 센서 0 은 대상 아님
    out = m([x0, x1])
    check("M9 비대상 센서는 같은 텐서 객체(is)로 통과", out[0] is x0 and out[1] is not x1)


# ── M10~M13: 센서별 설정(DRN-261230-01) ─────────────────────────────────────
def test_M10_scalar_state_dict():
    """스칼라 설정의 state_dict 키·모양이 체크포인트와 정확히 같다."""
    m = SparseSplat([1], kernel=5, beta_init=300.0, learn=True)
    sd = m.state_dict()
    exp_keys = ['log_beta.1', 'kernel_logit.1', 'score.1.0.weight',
                'score.1.0.bias', 'score.1.2.weight', 'score.1.2.bias']
    exp_shapes = {'log_beta.1': (1,), 'kernel_logit.1': (25,),
                  'score.1.0.weight': (8, 3, 1, 1), 'score.1.0.bias': (8,),
                  'score.1.2.weight': (1, 8, 1, 1), 'score.1.2.bias': (1,)}
    keys_ok = list(sd.keys()) == exp_keys
    shapes_ok = keys_ok and all(tuple(sd[k].shape) == exp_shapes[k] for k in exp_keys)
    check("M10 스칼라 설정 state_dict 키 목록·모양이 체크포인트와 일치",
          keys_ok and shapes_ok, f"keys={list(sd.keys())}")


def test_M11_dict_matches_standalone():
    """dict 설정 센서별 출력이 각 단독 층과 같다(learn=False)."""
    x1 = unique_key_sparse(12, 12, density=0.05, max_key=0.12, seed=40)
    x2 = sparse_lidar(3, 12, 12, density=0.08, seed=41).unsqueeze(0)
    xs = [torch.zeros(1, 3, 12, 12), x1, x2]
    m = SparseSplat([1, 2], kernel={1: 5, 2: 3}, key_ch={1: 0, 2: None},
                    beta_init={1: 300.0}, learn=False)
    out = m(xs)
    s1 = SparseSplat([1], kernel=5, key_ch=0, beta_init=300.0, learn=False)
    s2 = SparseSplat([2], kernel=3, key_ch=None, learn=False)
    o1 = s1(xs)[1]
    o2 = s2(xs)[2]
    d1 = (out[1] - o1).abs().max().item()
    d2 = (out[2] - o2).abs().max().item()
    check("M11 dict 설정 센서 1·2 출력이 각 단독 층과 |Δ|<1e-6",
          d1 < 1e-6 and d2 < 1e-6, f"d1={d1:.1e} d2={d2:.1e}")


def test_M12_key_none_avg():
    """key_ch None → 창 안 유효 점 평균. learn=True 초기 출력도 같다. log_beta 키 없음."""
    x = sparse_lidar(3, 12, 12, density=0.1, seed=50).unsqueeze(0)
    ref = brute_avg(x, 5)
    mf = SparseSplat([0], kernel=5, key_ch=None, learn=False)
    of = mf([x])[0]
    df = (of - ref).abs().max().item()
    no_lb_false = (len(mf.state_dict()) == 0)
    mt = SparseSplat([0], kernel=5, key_ch=None, learn=True)
    mt.eval()
    with torch.no_grad():
        ot = mt([x])[0]
    dt = (ot - ref).abs().max().item()
    no_lb_true = ('0' not in mt.log_beta)
    check("M12 key_ch None → 유효 점 평균(learn F·T 초기)과 |Δ|<1e-5, log_beta 키 없음",
          df < 1e-5 and dt < 1e-5 and no_lb_false and no_lb_true,
          f"df={df:.1e} dt={dt:.1e} log_beta_no_key={no_lb_true}")


def test_M13_key_none_grad():
    """key_ch None·learn=True 기울기: kernel_logit·점수 마지막 conv 유한·≠0."""
    torch.manual_seed(13)
    x = torch.rand(1, 3, 16, 16)
    x = x * (torch.rand(1, 1, 16, 16) < 0.5).float()
    m = SparseSplat([0], kernel=5, key_ch=None, learn=True)
    m.train()
    out = m([x])[0]
    target = torch.rand_like(out)
    (out * target).sum().backward()
    kl = m.kernel_logit['0'].grad
    sc = m.score['0'][-1].weight.grad
    ok = all(g is not None and torch.isfinite(g).all() and torch.count_nonzero(g) > 0
             for g in (kl, sc)) and ('0' not in m.log_beta)
    check("M13 key_ch None·learn=True grad: kernel_logit·score 마지막 conv 유한·≠0", ok)


# ── W: 모델 배선 ───────────────────────────────────────────────────────────
MODALS = ['img', 'depth', 'event', 'lidar']
LIDAR_IDX = MODALS.index('lidar')
EVENT_IDX = MODALS.index('event')


def _cfg(sparse_splat=None, hires=True, taps=True):
    from tools.smoke_hires_adapter import _base_cfg, _taps_block, _hires_block
    cfg = _base_cfg(64)
    cfg['DATASET']['MODALS'] = list(MODALS)
    if taps:
        cfg['MODEL']['TAPS'] = _taps_block()
    if hires:
        cfg['MODEL']['HIRES_ADAPTER'] = _hires_block()
    if sparse_splat is not None:
        cfg['MODEL']['SPARSE_SPLAT'] = sparse_splat
    return cfg


def _build(cfg, seed=20261228):
    from semseg.models.reliadino.model import build_reliadino
    torch.manual_seed(seed)
    return build_reliadino(cfg, 6)


def _lidar_inputs(seed=5):
    xs = [torch.randn(1, 3, 64, 64) for _ in MODALS]
    xs[LIDAR_IDX] = sparse_lidar(3, 64, 64, seed=seed).unsqueeze(0)
    return xs


def test_W1_off():
    base = _build(_cfg())
    check("W1 SPARSE_SPLAT 없음 → sparse_splat is None", base.sparse_splat is None)


def test_W2_learn_false_frozen():
    base = _build(_cfg())
    on = _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'], 'LEARN': False}))
    sb, so = base.state_dict(), on.state_dict()
    keys_same = set(sb) == set(so)
    vals_same = keys_same and all(torch.equal(sb[k], so[k]) for k in sb)
    xs = _lidar_inputs()
    base.eval(); on.eval()
    with torch.no_grad():
        ob = base(xs, True)[0]
        oo = on(xs, True)[0]
    differs = not torch.equal(ob, oo)
    check("W2 LEARN false → state_dict 완전 동일, 희소 lidar forward 는 baseline 과 다름",
          keys_same and vals_same and differs,
          f"keys={keys_same} vals={vals_same} fwd_differs={differs}")


def test_W3_learn_true_keys():
    base = _build(_cfg())
    on = _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'], 'LEARN': True}))
    sb, so = base.state_dict(), on.state_dict()
    extra = set(so) - set(sb)
    prefix_ok = bool(extra) and all(k.startswith('sparse_splat.') for k in extra)
    shared_same = all(torch.equal(sb[k], so[k]) for k in sb if k in so)
    check("W3 LEARN true → 새 키는 sparse_splat.* 뿐, 나머지 키 값은 baseline 과 같다",
          prefix_ok and shared_same,
          f"extra≈{sorted(extra)[:2]} shared_same={shared_same}")


def _capture(model, xs):
    cap = {}
    orig = model._encode_all

    def enc_wrap(x):
        cap['enc'] = [t.detach().clone() for t in x]
        return orig(x)

    model._encode_all = enc_wrap
    h = None
    if model.hires is not None:
        def pre(mod, args):
            cap['hi'] = [t.detach().clone() for t in args[0]]
        h = model.hires.register_forward_pre_hook(pre)
    model.eval()
    try:
        with torch.no_grad():
            model(xs, True)
    finally:
        model._encode_all = orig
        if h is not None:
            h.remove()
    return cap


def test_W4_apply_paths():
    xs = _lidar_inputs(seed=7)
    raw = xs[LIDAR_IDX]

    def changed(cap_key, cap):
        return not torch.equal(cap[cap_key][LIDAR_IDX], raw)

    ok = True
    detail = []
    for apply in ('both', 'vit', 'hires'):
        m = _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'],
                                       'LEARN': False, 'APPLY': apply}))
        cap = _capture(m, xs)
        enc_c = changed('enc', cap)
        hi_c = changed('hi', cap)
        if apply == 'both':
            want = enc_c and hi_c
        elif apply == 'vit':
            want = enc_c and not hi_c
        else:
            want = (not enc_c) and hi_c
        detail.append(f"{apply}(enc={enc_c},hi={hi_c})")
        ok = ok and want

    # hires 꺼진 구성 + APPLY hires → ValueError
    raised = False
    try:
        _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'],
                                  'APPLY': 'hires'}, hires=False))
    except ValueError:
        raised = True
    ok = ok and raised
    check("W4 APPLY both·vit·hires 경로 구분 + hires-off APPLY hires ValueError",
          ok, " ".join(detail) + f" hires_off_raises={raised}")


def test_W5_zero_lidar_equiv():
    xs = [torch.randn(1, 3, 64, 64) for _ in MODALS]
    xs[LIDAR_IDX] = torch.zeros(1, 3, 64, 64)
    base = _build(_cfg())
    on = _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'], 'LEARN': False}))
    base.eval(); on.eval()
    with torch.no_grad():
        ob = base(xs, True)[0]
        oo = on(xs, True)[0]
    check("W5 lidar 전부 0 → LEARN false on·off forward 동일", torch.equal(ob, oo))


def test_W6_train_step_grad():
    m = _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'], 'LEARN': True}))
    m.train()
    xs = _lidar_inputs(seed=9)
    gt = torch.zeros(1, 64, 64, dtype=torch.long)
    out = m(xs, True, gt_mask=gt)
    logits = out[0]
    logits.float().sum().backward()
    grads = [p.grad for p in m.sparse_splat.parameters()]
    some = any(g is not None for g in grads)
    finite = all(torch.isfinite(g).all() for g in grads if g is not None)
    check("W6 학습 한 스텝 → sparse_splat 파라미터 grad 유한", some and finite,
          f"has_grad={some} finite={finite}")


def test_W7_per_sensor_wiring():
    """센서별 dict 배선: lidar 는 log_beta 있고 event(key_ch null)는 없다.
    forward·backward 통과. dict 에 MODALS 밖 이름이 있으면 ValueError."""
    ss = {'ENABLE': True, 'MODALS': ['lidar', 'event'],
          'KERNEL': {'lidar': 5, 'event': 3},
          'KEY_CH': {'lidar': 0, 'event': None},
          'BETA_INIT': {'lidar': 300.0}}
    m = _build(_cfg(sparse_splat=ss))
    sd = m.state_dict()
    has_lidar_lb = f'sparse_splat.log_beta.{LIDAR_IDX}' in sd
    no_event_lb = f'sparse_splat.log_beta.{EVENT_IDX}' not in sd
    # event 쪽은 kernel_logit·score 는 있어야 한다(거리 항만 없음).
    event_has_kl = f'sparse_splat.kernel_logit.{EVENT_IDX}' in sd
    # forward·backward
    m.train()
    xs = _lidar_inputs(seed=11)
    gt = torch.zeros(1, 64, 64, dtype=torch.long)
    out = m(xs, True, gt_mask=gt)
    out[0].float().sum().backward()
    grads = [p.grad for p in m.sparse_splat.parameters()]
    some = any(g is not None for g in grads)
    finite = all(torch.isfinite(g).all() for g in grads if g is not None)
    # MODALS 밖 이름 → ValueError
    raised = False
    try:
        _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar', 'event'],
                                  'KERNEL': {'depth': 5}}))
    except ValueError:
        raised = True
    ok = (has_lidar_lb and no_event_lb and event_has_kl and some and finite and raised)
    check("W7 센서별 dict 배선: lidar log_beta 있음·event 없음, fwd/bwd, 밖 이름 ValueError",
          ok, f"lidar_lb={has_lidar_lb} event_lb={no_event_lb} event_kl={event_has_kl} "
              f"bwd={some and finite} raises={raised}")


def test_W8_scalar_keys_unchanged():
    """스칼라 설정 모델의 sparse_splat.* 키·모양이 수정 전과 같다(M10 + 접두어)."""
    on = _build(_cfg(sparse_splat={'ENABLE': True, 'MODALS': ['lidar'], 'LEARN': True}))
    sd = on.state_dict()
    li = str(LIDAR_IDX)
    got = sorted(k for k in sd if k.startswith('sparse_splat.'))
    exp = {f'sparse_splat.log_beta.{li}': (1,),
           f'sparse_splat.kernel_logit.{li}': (25,),
           f'sparse_splat.score.{li}.0.weight': (8, 3, 1, 1),
           f'sparse_splat.score.{li}.0.bias': (8,),
           f'sparse_splat.score.{li}.2.weight': (1, 8, 1, 1),
           f'sparse_splat.score.{li}.2.bias': (1,)}
    keys_ok = set(got) == set(exp)
    shapes_ok = keys_ok and all(tuple(sd[k].shape) == s for k, s in exp.items())
    check("W8 스칼라 설정 모델의 sparse_splat.* 키·모양이 수정 전과 일치",
          keys_ok and shapes_ok, f"keys={got}")


def main():
    torch.set_num_threads(2)
    print("[SPARSE-SPLAT SMOKE]")
    test_M1_zero_input()
    test_M2_learn_false_no_params()
    test_M3_big_beta_argmin()
    test_M4_zero_beta_avg()
    test_M5_single_point()
    test_M6_learn_init_equals_false()
    test_M7_grad()
    test_M8_autocast()
    test_M9_passthrough()
    test_M10_scalar_state_dict()
    test_M11_dict_matches_standalone()
    test_M12_key_none_avg()
    test_M13_key_none_grad()
    test_W1_off()
    test_W2_learn_false_frozen()
    test_W3_learn_true_keys()
    test_W4_apply_paths()
    test_W5_zero_lidar_equiv()
    test_W6_train_step_grad()
    test_W7_per_sensor_wiring()
    test_W8_scalar_keys_unchanged()
    if _FAILS:
        print(f"FAIL {len(_FAILS)}건: {_FAILS}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
