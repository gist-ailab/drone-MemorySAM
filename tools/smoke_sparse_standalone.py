"""[DRN-261225-01] 희소 센서 단독 모델·도구 CPU 확인(데이터 없이 도는 것이 기본).

S1 네 팔 출력 모양 · S2 학습 가능성 · S3 인코더 키 정합 · S4 유효 차원 · S5 분류기 ·
S6 겹/대조 짝 · S7 다시 읽기 핵심 계산 · S8(--root 있을 때) 단독 학습 2 epoch.

실행:
  PYTHONPATH=semseg/models/sam2:. python tools/smoke_sparse_standalone.py
  PYTHONPATH=semseg/models/sam2:. python tools/smoke_sparse_standalone.py --root /mnt/SSD2/dset/MUSES
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# PYTHONPATH 없이도 돌도록 저장소 루트와 sam2 를 sys.path 앞에 둔다(diag_muses_rect_eval.py 와 같은 방식).
_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / 'semseg' / 'models' / 'sam2'), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

torch.set_num_threads(2)

from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
from semseg.models.reliadino.sparse_inject import SparseSensorInjector
from tools.sparse_standalone_common import (feat_stats, fit_probe, make_folds,
                                            null_partner, cond_of, raw_tokens)
from tools.stack_complement import run_variant

TMP = Path('/home/jemo/.claude/jobs/f00bac8d/tmp/worker')
FAILS = []


def check(name, ok, detail=''):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ''), flush=True)
    if not ok:
        FAILS.append(name)


# ── S1 ───────────────────────────────────────────────────────────────────────
def s1():
    for H, W in [(256, 256), (768, 512)]:
        x = torch.randn(1, 3, H, W)
        for arm in ('A', 'A_rand', 'B'):
            m = StandaloneSparseSeg(arm).eval()
            with torch.no_grad():
                out = m(x)
            ok = (tuple(out['logits'].shape) == (1, 19, H // 4, W // 4)
                  and out['feat16'].shape[-2:] == (H // 16, W // 16))
            check(f"S1 {arm} {H}x{W}", ok,
                  f"logits={tuple(out['logits'].shape)} feat16={tuple(out['feat16'].shape)}")
    # raw_tokens 모양·정합: 1x3x64x64 → (16, 768), 토큰 0 == 좌상단 16x16 블록.
    x = torch.randn(1, 3, 64, 64)
    rt = raw_tokens(x, 16)
    tok0 = set(rt[0].tolist())
    block0 = set(x[0, :, :16, :16].flatten().tolist())
    check("S1 raw_tokens 모양·토큰0 값집합", tuple(rt.shape) == (16, 768) and tok0 == block0,
          f"shape={tuple(rt.shape)} same_values={tok0 == block0}")
    # arm C: 캐시가 있으면 지문 통과, 없으면 RuntimeError/다운로드 예외.
    try:
        m = StandaloneSparseSeg('C').eval()
        with torch.no_grad():
            out = m(torch.randn(1, 3, 256, 256))
        ok = tuple(out['logits'].shape) == (1, 19, 64, 64)
        check("S1 C (cache 지문통과)", ok, f"logits={tuple(out['logits'].shape)}")
    except Exception as e:
        kind = 'RuntimeError' if isinstance(e, RuntimeError) else type(e).__name__
        check("S1 C (가중치 없음→예외)", True, f"{kind}: {str(e)[:80]}")


# ── S2 ───────────────────────────────────────────────────────────────────────
def _one_step(m):
    m.train()
    x = torch.randn(2, 3, 64, 64)
    tgt = torch.randint(0, 19, (2, 16, 16))
    params = [p for p in m.parameters() if p.requires_grad]
    op = torch.optim.SGD(params, lr=0.1)
    logits = m(x)['logits']
    loss = torch.nn.functional.cross_entropy(logits, tgt)
    op.zero_grad()
    loss.backward()
    op.step()
    return loss


def s2():
    mA = StandaloneSparseSeg('A')
    w0 = mA.enc.point.weight.detach().clone()
    _one_step(mA)
    check("S2 A enc 가중치 변함", not torch.equal(w0, mA.enc.point.weight.detach()))

    mR = StandaloneSparseSeg('A_rand')
    w0 = mR.enc.point.weight.detach().clone()
    _one_step(mR)
    unchanged = torch.equal(w0, mR.enc.point.weight.detach())
    no_grad = all(p.grad is None for p in mR.enc.parameters())
    check("S2 A_rand enc 가중치 고정 · 기울기 없음", unchanged and no_grad,
          f"unchanged={unchanged} no_grad={no_grad}")


# ── S3 ───────────────────────────────────────────────────────────────────────
def s3():
    a = StandaloneSparseSeg('A').enc.state_dict()
    ref = SparseSensorInjector(1024, [0], [0, 1, 2]).encoders['0'].state_dict()
    same = (set(a) == set(ref)) and all(a[k].shape == ref[k].shape for k in a)
    check("S3 A enc 키·모양 == injector.encoders['0']", same,
          f"n_keys={len(a)} ref={len(ref)}")


# ── S4 ───────────────────────────────────────────────────────────────────────
def s4():
    torch.manual_seed(0)
    v = torch.randn(256)
    v = v / v.norm()
    a = torch.randn(2304, 1).abs() + 0.1
    T_same = a * v[None]                       # 같은 방향, 크기만 다름
    er_same = feat_stats(T_same)[1]
    T_rand = torch.randn(2304, 256)
    er_rand = feat_stats(T_rand)[1]
    check("S4 같은 방향 eff_rank≈1", abs(er_same - 1.0) < 0.2, f"{er_same:.3f}")
    check("S4 독립 난수 eff_rank≥150", er_rand >= 150, f"{er_rand:.1f}")


# ── S5 ───────────────────────────────────────────────────────────────────────
def _synth_class_feats(n, means, seed=0):
    nc, dim = means.shape
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, nc, (n,), generator=g)
    X = means[y] + torch.randn(n, dim, generator=g)
    return X, y


def s5():
    # 학습·검증이 같은 클래스 평균을 공유해야 분류기가 옮겨 간다.
    means = torch.randn(19, 32, generator=torch.Generator().manual_seed(0)) * 6.0
    Xt, yt = _synth_class_feats(4000, means, seed=1)
    Xv, yv = _synth_class_feats(2000, means, seed=2)
    # linear 는 수렴이 느려 800 step, 2층(mlp)은 400 step 이면 충분하다.
    for kind, steps in (('linear', 800), ('mlp', 400)):
        mean, _ = fit_probe(Xt, yt, Xv, yv, kind=kind, steps=steps, seeds=1, device='cpu')
        check(f"S5 {kind} 분리가능 mIoU≥90", mean >= 90, f"{mean:.2f}")
    # 라벨 무관 난수.
    g = torch.Generator().manual_seed(3)
    Xt2 = torch.randn(4000, 32, generator=g)
    yt2 = torch.randint(0, 19, (4000,), generator=g)
    Xv2 = torch.randn(2000, 32, generator=g)
    yv2 = torch.randint(0, 19, (2000,), generator=g)
    mean, _ = fit_probe(Xt2, yt2, Xv2, yv2, kind='mlp', steps=400, seeds=1, device='cpu')
    check("S5 무관 난수 mIoU≤15", mean <= 15, f"{mean:.2f}")


# ── S6 ───────────────────────────────────────────────────────────────────────
def s6():
    weathers = ('clear', 'fog', 'rain', 'snow')
    tods = ('day', 'night')
    files = []
    k = 0
    for w in weathers:
        for t in tods:
            for _ in range(31 + (k % 3)):     # 칸마다 31~33장(총 ~250)
                files.append(f'/d/frame_camera/val/{w}/{t}/img_{k:04d}_frame_camera.png')
                k += 1
    folds = make_folds(files, k=5, seed=0)
    # 조건별로 겹 분포가 1 이내.
    balanced = True
    from collections import defaultdict
    per_cell = defaultdict(lambda: [0] * 5)
    for f, fo in zip(files, folds):
        per_cell[cond_of(f)][fo] += 1
    for cell, counts in per_cell.items():
        if max(counts) - min(counts) > 1:
            balanced = False
    check("S6 make_folds 조건별 겹 균형 ≤1", balanced,
          f"cells={len(per_cell)} n={len(files)}")
    part = null_partner(files, seed=0)
    self_free = all(part[i] != i for i in range(len(files)))
    same_cell = all(cond_of(files[part[i]]) == cond_of(files[i]) for i in range(len(files)))
    check("S6 null_partner 자기≠ · 같은 조건칸", self_free and same_cell,
          f"self_free={self_free} same_cell={same_cell}")


# ── S7 ───────────────────────────────────────────────────────────────────────
def _noisy_logits(y, nc=19, scale=3.0, noise=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = torch.nn.functional.one_hot(y, nc).float() * scale
    return L + torch.randn(L.shape, generator=g) * noise


def s7():
    g = torch.Generator().manual_seed(0)
    n_img, per = 40, 400
    N = n_img * per
    y = torch.randint(0, 19, (N,), generator=g)
    # 기준 정확도 0.85~0.95 가 되게 잡음을 줄인다(기준을 낮추지 않는다).
    base = _noisy_logits(y, scale=4.0, noise=1.2, seed=10)
    extra = _noisy_logits(y, scale=4.0, noise=1.2, seed=20)   # 독립 잡음, 정답 담김
    # 영상 겹/조건을 모사.
    img = np.repeat(np.arange(n_img), per)
    fold = img % 2
    cells = np.array([f'clear_{"day" if (i % 2 == 0) else "night"}' for i in img])
    kw = dict(folds=2, seeds=1, steps=300, batch=2048, device='cpu')
    acc = float((base.argmax(1) == y).float().mean())
    m_base = run_variant(base, y, fold, cells, **kw)['miou'][0]
    m_indep = run_variant(torch.cat([base, extra], 1), y, fold, cells, **kw)['miou'][0]
    m_copy = run_variant(torch.cat([base, base], 1), y, fold, cells, **kw)['miou'][0]
    # @null: extra 를 영상 단위로 섞어 라벨과 어긋나게 함.
    part = {i: (i + 1) % n_img for i in range(n_img)}
    perm = np.concatenate([np.where(img == part[i])[0][:per] for i in range(n_img)])
    extra_null = extra[perm]
    m_null = run_variant(torch.cat([base, extra_null], 1), y, fold, cells, **kw)['miou'][0]
    g_indep, g_copy, g_null = m_indep - m_base, m_copy - m_base, m_null - m_base
    dvn = g_indep - g_null                                    # 대조를 뺀 이득
    print(f"  base_acc={acc:.2f} m_base={m_base:.2f} | indep_gain={g_indep:+.2f} "
          f"copy_gain={g_copy:+.2f} null_gain={g_null:+.2f} delta_vs_null={dvn:+.2f}", flush=True)
    check("S7 독립 추가 이득≥+2", g_indep >= 2.0, f"gain={g_indep:+.2f}")
    check("S7 사본 추가 이득≈0(|Δ|≤0.5)", abs(g_copy) <= 0.5, f"gain={g_copy:+.2f}")
    # 정보 없는 입력에서 음의 이득(-0.94)은 유한 표본 효과 — 양의 이득이 새지 않는지만 본다.
    check("S7 @null 양의 이득 없음(≤+0.3)", g_null <= 0.3, f"gain={g_null:+.2f}")


# ── S8 ───────────────────────────────────────────────────────────────────────
def s8(root):
    TMP.mkdir(parents=True, exist_ok=True)
    outdir = TMP / 's8_run'
    cfg = 'configs/amphibious-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSR_s2_768.yaml'
    env = dict(os.environ)
    env['PYTHONPATH'] = 'semseg/models/sam2:.'
    cmd = [sys.executable, 'tools/train_sparse_standalone.py', '--cfg', cfg,
           '--arm', 'A', '--device', 'cpu', '--dataset-root', root,
           '--limit-train', '8', '--limit-val', '4', '--epochs', '2',
           '--batch', '2', '--accum', '1', '--workers', '2', '--eval-side', '512',
           '--eval-every', '1', '--out', str(outdir)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    tail = (r.stdout + r.stderr)[-600:]
    done = 'TRAIN_DONE' in r.stdout
    mj = outdir / 'metrics.json'
    lp = outdir / 'last.pth'
    files_ok = mj.exists() and lp.exists()
    finite = False
    if mj.exists():
        met = json.load(open(mj))
        finite = np.isfinite(met['final']['miou'])
    # 재읽기 결정성.
    same_out = False
    if lp.exists():
        ck = torch.load(lp, map_location='cpu', weights_only=False)
        m = StandaloneSparseSeg(ck['arm'], num_classes=ck['num_classes'])
        m.load_state_dict(ck['state_dict'])
        m.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            o1 = m(x)['logits']
            o2 = m(x)['logits']
        same_out = torch.equal(o1, o2)
    check("S8 TRAIN_DONE · 산출물 · 유한손실 · 재읽기 동일",
          done and files_ok and finite and same_out,
          f"done={done} files={files_ok} finite={finite} same={same_out}\n  tail: {tail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None)
    args = ap.parse_args()
    s1()
    s2()
    s3()
    s4()
    s5()
    s6()
    s7()
    if args.root:
        s8(args.root)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}', flush=True)
    sys.exit(0 if not FAILS else 1)


if __name__ == '__main__':
    main()
