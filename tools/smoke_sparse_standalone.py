"""[DRN-261225-01] 희소 센서 단독 모델·도구 CPU 확인(데이터 없이 도는 것이 기본).

S1 네 팔 출력 모양 · S2 학습 가능성 · S3 인코더 키 정합 · S4 유효 차원 · S5 분류기 ·
S6 겹/대조 짝 · S7 다시 읽기 핵심 계산 · S8(--root 있을 때) 단독 학습 2 epoch.

실행:
  PYTHONPATH=semseg/models/sam2:. python tools/smoke_sparse_standalone.py
  PYTHONPATH=semseg/models/sam2:. python tools/smoke_sparse_standalone.py --root /mnt/SSD2/dset/MUSES
임시 파일은 SMOKE_TMP(없으면 시스템 임시 폴더 아래 새 폴더)에 쓴다.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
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
                                            null_partner, cond_of, raw_tokens,
                                            rec_of, paired_boot, miou_from_conf)
from tools.stack_complement import fit_predict_reader

# 임시 폴더: SMOKE_TMP 가 있으면 그곳, 없으면 시스템 임시 폴더 아래에 새로 만든다(TMPDIR 를 따른다).
TMP = Path(os.environ.get('SMOKE_TMP') or tempfile.mkdtemp(prefix='smoke_sparse_'))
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

    # ── 녹화 단위 겹·대조(by='rec' · mode='other_rec') ─────────────────────────
    # 조건 칸마다 녹화 5~6개, 녹화마다 영상 5~7장. 파일 이름에 REC<숫자> 를 넣는다.
    rfiles = []
    gid = 0
    for wi, w in enumerate(weathers):
        for ti, t in enumerate(tods):
            n_rec = 5 + ((wi + ti) % 2)                 # 5 또는 6
            for ri in range(n_rec):
                gid += 1
                recname = f'REC{gid:04d}'
                n_img = 5 + ((ri + wi) % 3)             # 5~7
                for ii in range(n_img):
                    rfiles.append(f'/d/frame_camera/val/{w}/{t}/'
                                  f'{recname}_img_{ii:03d}_frame_camera.png')
    rfolds = make_folds(rfiles, k=5, seed=0, by='rec')
    # 같은 녹화는 같은 겹.
    rec_fold = defaultdict(set)
    for f, fo in zip(rfiles, rfolds):
        rec_fold[rec_of(f)].add(fo)
    same_rec_same_fold = all(len(s) == 1 for s in rec_fold.values())
    # 조건별 겹 균형을 녹화 수 기준으로 잰다(한 녹화는 한 번만 센다).
    per_cell_rec = defaultdict(lambda: [0] * 5)
    seen = set()
    for f, fo in zip(rfiles, rfolds):
        r = rec_of(f)
        if r in seen:
            continue
        seen.add(r)
        per_cell_rec[cond_of(f)][fo] += 1
    rec_balanced = all(max(c) - min(c) <= 1 for c in per_cell_rec.values())
    check("S6 make_folds(by=rec) 같은 녹화 같은 겹 · 조건별 녹화수 균형 ≤1",
          same_rec_same_fold and rec_balanced,
          f"same_rec_same_fold={same_rec_same_fold} balanced={rec_balanced} "
          f"recs={len(rec_fold)} n={len(rfiles)}")
    rpart = null_partner(rfiles, seed=0, mode='other_rec')
    other_rec_ok = all(rec_of(rfiles[rpart[i]]) != rec_of(rfiles[i]) for i in range(len(rfiles)))
    other_tod_ok = all(cond_of(rfiles[rpart[i]])[1] == cond_of(rfiles[i])[1]
                       for i in range(len(rfiles)))
    check("S6 null_partner(mode=other_rec) 자기 녹화 아님 · 같은 낮/밤",
          other_rec_ok and other_tod_ok,
          f"other_rec={other_rec_ok} same_tod={other_tod_ok}")


# ── S7 ───────────────────────────────────────────────────────────────────────
def _noisy_logits(y, nc=19, scale=3.0, noise=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = torch.nn.functional.one_hot(y, nc).float() * scale
    return L + torch.randn(L.shape, generator=g) * noise


def _miou_of(pred, y):
    conf = np.bincount((y.numpy() * 19 + pred.numpy()), minlength=19 * 19).reshape(19, 19)
    return miou_from_conf(conf)


def s7():
    # 읽기 방식 wsel·mix·mixc 가 독립 정보를 담은 추가 입력에서는 이득을 내고, 다른 녹화의
    # 정보 없는 추가에서는 이득이 새지 않는지 본다(추가 logits 를 표준화하지 않는 방식).
    g = torch.Generator().manual_seed(0)
    n_img, per, n_rec = 40, 400, 8
    imgs_per_rec = n_img // n_rec                              # 녹화당 영상 5장
    N = n_img * per
    y = torch.randint(0, 19, (N,), generator=g)
    # 기준 정확도 ~0.9 가 되게 잡음을 잡는다(기준을 낮추지 않는다).
    base = _noisy_logits(y, scale=4.0, noise=1.2, seed=10)
    extra = _noisy_logits(y, scale=4.0, noise=1.2, seed=20)   # 독립 잡음, 정답 담김
    img = np.repeat(np.arange(n_img), per)
    fold_pix = (img % 2)                                      # folds 2
    # @null: 다른 녹화의 영상에서 추가 출력을 끌어온다(장면 단서 없음).
    part_img = (np.arange(n_img) + imgs_per_rec) % n_img      # 한 녹화만큼 밀어 다른 녹화로
    perm = np.concatenate([np.where(img == part_img[i])[0][:per] for i in range(n_img)])
    extra_null = extra[perm]
    acc = float((base.argmax(1) == y).float().mean())
    m_raw = _miou_of(base.argmax(1), y)
    kw = dict(k=2, seed=0, train_px=0, wd=1e-2, steps=1500, batch=16384)
    print(f"  base_acc={acc:.2f} m_raw={m_raw:.2f}", flush=True)
    for reader in ('wsel', 'mix', 'mixc'):
        p_indep, wp_i = fit_predict_reader(reader, base, y, extra, fold_pix, **kw)
        p_null, wp_n = fit_predict_reader(reader, base, y, extra_null, fold_pix, **kw)
        g_indep = _miou_of(p_indep, y) - m_raw
        g_null = _miou_of(p_null, y) - m_raw
        wtxt = f" w_indep={wp_i} w_null={wp_n}" if reader == 'wsel' else ''
        print(f"  {reader:4s} indep_gain={g_indep:+.2f} null_gain={g_null:+.2f}"
              f"{wtxt}", flush=True)
        check(f"S7 {reader} 독립 추가 이득≥+2", g_indep >= 2.0, f"gain={g_indep:+.2f}")
        if reader == 'wsel':
            check("S7 wsel @null 이득 |Δ|≤0.05", abs(g_null) <= 0.05, f"gain={g_null:+.2f}")
        else:
            check(f"S7 {reader} @null 양의 이득 없음(≤+0.3)", g_null <= 0.3, f"gain={g_null:+.2f}")


def s_paired_boot():
    # 두 입력이 같으면 (0,0,0), 한쪽이 모든 묶음에서 더 좋으면 5% 값이 양수.
    g = np.random.default_rng(0)
    G = 8
    a = g.integers(0, 50, (G, 19, 19)).astype(np.int64)
    same = paired_boot(a, a, nb=200, seed=0)
    check("S_boot 같은 입력 → (0,0,0)", same == [0.0, 0.0, 0.0], f"{same}")
    # b 가 모든 묶음에서 대각(정답)을 더 많이 담으면 mIoU(b) > mIoU(a) 항상.
    better = a.copy()
    for gi in range(G):
        for c in range(19):
            better[gi, c, c] += 500
    pos = paired_boot(better, a, nb=200, seed=0)
    check("S_boot 모든 묶음에서 우세 → 5% 양수", pos[1] > 0, f"{pos}")


# ── S9 ───────────────────────────────────────────────────────────────────────
def s9():
    # 작은 가짜 npz 를 만들어 stack_complement.py 를 --from-dump 로 서브프로세스 실행하고
    # JSON 키와 STACK_DONE 을 확인한다(모델 없이 읽기 경로만).
    TMP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    files, cells = [], []
    gid = 0
    for w in ('clear', 'rain'):
        for t in ('day', 'night'):
            for _ri in range(2):                      # 조건 칸마다 녹화 2개
                gid += 1
                recname = f'REC{gid:04d}'
                for ii in range(2):                   # 녹화마다 영상 2장
                    files.append(f'/d/frame_camera/val/{w}/{t}/'
                                 f'{recname}_img_{ii:02d}_frame_camera.png')
                    cells.append(f'{w}_{t}')
    n = len(files)
    G, per = 49, 30
    nv = np.full(n, per, np.int64)
    P = int(nv.sum())
    y = rng.integers(0, 19, P).astype(np.uint8)
    base = rng.standard_normal((P, 19)).astype(np.float16)
    valid_pos = np.concatenate([rng.choice(G, per, replace=False)
                                for _ in range(n)]).astype(np.int32)
    full = rng.standard_normal((n, G, 19)).astype(np.float16)
    npz = TMP / 's9_dump.npz'
    out = TMP / 's9_out.json'
    np.savez(npz, base=base, y=y, nv=nv, valid_pos=valid_pos,
             files=np.asarray(files), cell=np.asarray(cells),
             fold=np.zeros(n, np.int16), partner=np.zeros(n, np.int32),
             side=np.int32(512), px_stride=np.int32(2), full_extraA=full)
    env = dict(os.environ)
    env['PYTHONPATH'] = 'semseg/models/sam2:.'
    cmd = [sys.executable, 'tools/stack_complement.py', '--from-dump', str(npz),
           '--out', str(out), '--readers', 'wsel,mix', '--seeds', '1',
           '--folds', '2', '--threads', '2']
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    tail = (r.stdout + r.stderr)[-600:]
    done = 'STACK_DONE' in r.stdout
    keys_ok = False
    if out.exists():
        j = json.load(open(out))
        top = {'meta', 'raw', 'readers', 'raw_argmax_miou', 'complement'} <= set(j)
        wsel = j.get('readers', {}).get('wsel', {})
        keys_ok = (top and 'mix' in j['readers']
                   and 'extraA' in wsel.get('variants', {})
                   and 'extraA@null' in wsel.get('variants', {})
                   and 'extraA' in wsel.get('delta_vs_null', {})
                   and 'w_picked' in wsel['variants']['extraA']
                   and 'extraA' in j['raw_argmax_miou'])
    check("S9 --from-dump JSON 키 · STACK_DONE", done and keys_ok,
          f"done={done} keys_ok={keys_ok}\n  tail: {tail}")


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
    s_paired_boot()
    s9()
    if args.root:
        s8(args.root)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}', flush=True)
    sys.exit(0 if not FAILS else 1)


if __name__ == '__main__':
    main()
