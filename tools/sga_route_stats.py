"""[DRN-261217-01] 값 교환 SGA 의 교환 경로 통계 — 추론만.

지점 k(4곳) × 받는 센서별로, 조건(정상 입력, 센서 하나를 0 으로 채운 입력)마다
  - 출처 무게 a(다른 센서 3개에 대한 softmax, 합 1)의 평균
  - 빌림 배율 borrow(= 2·sigmoid, 초기값 1)의 평균과 이미지 안 위치별 표준편차
를 이미지에 대해 평균한다. 학습된 지점별 교환 이득 xchg_gain 도 함께 적는다.
로더·모델 로드·0 채움은 tools/probe_sensor_reliance.py 와 같은 호출을 쓴다.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, '.')
import val as valmod  # noqa: E402
from tools.missing_modality_eval import zero_fill  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--cfg', required=True)
ap.add_argument('--model_path', required=True)
ap.add_argument('--dataset-root', default=None, dest='root')
ap.add_argument('--out', required=True)
ap.add_argument('--split', default='val')
ap.add_argument('--max-imgs', type=int, default=120, dest='n')
a = ap.parse_args()

cfg = yaml.safe_load(open(a.cfg))
ds = cfg['DATASET']
if a.root:
    ds['ROOT'] = a.root
if isinstance(ds.get('PHYSAUG'), dict):
    ds['PHYSAUG']['ENABLE'] = False
device = torch.device(cfg.get('DEVICE', 'cuda'))
valmod.setup_cudnn()
tf = valmod.get_val_augmentation(cfg['EVAL']['IMAGE_SIZE'], dataset_cfg=ds)
dataset, _ = valmod.create_dataset(ds, a.split, tf, a.split, macvi=False, eval_day=False)
model = valmod.load_model(cfg, Path(a.model_path), device)
model.eval()
core = model.module if hasattr(model, 'module') else model
sga = core.encoder.sga
assert sga is not None and sga.exchange != 'none', 'EXCHANGE 가 꺼져 있다'
names = list(ds['MODALS'])
apply_idx = list(sga.apply_indices)
A = len(apply_idx)
sga.stash_guidance = True
gain = [float(x) for x in sga.xchg_gain.detach().flatten().cpu()]

picked = np.unique(np.round(np.linspace(0, len(dataset) - 1, a.n)).astype(int)).tolist()
conds = ['clean'] + [f'zero_{n}' for n in names]
# w[c][recv, src, k] = 출처 무게 평균(자기 자신 칸은 nan), b[c][recv, k], bs[c][recv, k]
W = {c: np.zeros((A, A, 4)) for c in conds}
Bm = {c: np.zeros((A, 4)) for c in conds}
Bs = {c: np.zeros((A, 4)) for c in conds}
with torch.no_grad():
    for it, idx in enumerate(picked):
        base = [im.unsqueeze(0).to(device) for im in dataset[idx][0]]
        for ci, c in enumerate(conds):
            x = base if ci == 0 else zero_fill(base, (ci - 1,))
            sga._last_route = None
            model(x, multimask_output=True)
            r = sga._last_route
            assert r is not None and len(r) == A * 4, (None if r is None else len(r))
            for p, m in enumerate(apply_idx):
                others = [s for s in apply_idx if s != m]
                for k in range(4):
                    aw, bo = r[(m, k)]
                    for q, s in enumerate(others):
                        W[c][p, apply_idx.index(s), k] += float(aw[:, q].mean())
                    Bm[c][p, k] += float(bo.mean())
                    Bs[c][p, k] += float(bo.flatten().std())
        if it % 20 == 0:
            print(f'[route] {it + 1}/{len(picked)}', flush=True)
n = len(picked)
an = [names[i] for i in apply_idx]
out = {'cfg': a.cfg, 'ckpt': a.model_path, 'ckpt_md5': hashlib.md5(open(a.model_path, 'rb').read()).hexdigest(),
       'eval_image_size': cfg['EVAL']['IMAGE_SIZE'], 'split': a.split, 'n_images': n, 'apply_modals': an, 'xchg_gain_k': gain,
       'source_weight[cond][recv][src][k]': {c: (W[c] / n).round(4).tolist() for c in conds},
       'borrow_mean[cond][recv][k]': {c: (Bm[c] / n).round(4).tolist() for c in conds},
       'borrow_pos_std[cond][recv][k]': {c: (Bs[c] / n).round(4).tolist() for c in conds}}
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(out, open(Path(a.out) / 'route_stats.json', 'w'), indent=1, ensure_ascii=False)
print('xchg_gain_k', [round(x, 4) for x in gain])
for c in conds:
    print(f'== {c}')
    for k in (2, 3):
        print(f'  k{k}: 받는 센서 | 출처 무게({" ".join(an)}) | 빌림 배율 평균 · 위치별 표준편차')
        for p, nm in enumerate(an):
            print(f'    {nm:6s} | ' + ' '.join('  -  ' if q == p else f'{W[c][p, q, k] / n:.3f}' for q in range(A))
                  + f' | {Bm[c][p, k] / n:.3f} · {Bs[c][p, k] / n:.3f}')
    print('  k0·k1 빌림 배율 평균:', [[round(Bm[c][p, k] / n, 3) for k in (0, 1)] for p in range(A)])
print('ROUTE_STATS_DONE')
