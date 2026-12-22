"""[DRN-261217-02] 세기 게이트 SGA 의 게이트 값 통계 — 추론만.

조건: 정상 입력, 센서 하나를 0 으로 채운 입력(센서 수만큼). 지점 k(4곳) × 센서별로
  - 게이트 평균(센서 축 합 = 센서 수, 초기값 1)
  - 이미지 안 위치별 표준편차의 평균
  - 게이트 > 1.5 / < 0.5 인 위치 비율
을 이미지에 대해 평균한다. 로더·모델 로드·0 채움은 tools/probe_sensor_reliance.py 와 같은 호출을 쓴다.
사용: CUDA_VISIBLE_DEVICES=<g> python gate_stats.py --cfg <eval cfg> --model_path <ckpt> --dataset-root <root> --out <dir> [--max-imgs 120]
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
assert sga is not None and sga.res_gate != 'none', 'RES_GATE 가 꺼져 있다'
names = list(ds['MODALS'])
M = len(names)
apply_idx = list(sga.apply_indices)
sga.stash_guidance = True
alpha = [float(x) for x in sga.alpha.detach().flatten().cpu()]

picked = np.unique(np.round(np.linspace(0, len(dataset) - 1, a.n)).astype(int)).tolist()
conds = ['clean'] + [f'zero_{n}' for n in names]
keys = ('mean', 'pos_std', 'frac_gt1.5', 'frac_lt0.5', 'min', 'max')
acc = {c: {k: np.zeros((len(apply_idx), 4)) for k in keys} for c in conds}
sum_check = []
with torch.no_grad():
    for it, idx in enumerate(picked):
        base = [im.unsqueeze(0).to(device) for im in dataset[idx][0]]
        for ci, c in enumerate(conds):
            x = base if ci == 0 else zero_fill(base, (ci - 1,))
            sga._last_gate = None
            model(x, multimask_output=True)
            g = sga._last_gate
            assert g is not None and len(g) == len(apply_idx) * 4, (None if g is None else len(g))
            for p, m in enumerate(apply_idx):
                for k in range(4):
                    t = g[(m, k)].flatten()
                    acc[c]['mean'][p, k] += float(t.mean())
                    acc[c]['pos_std'][p, k] += float(t.std())
                    acc[c]['frac_gt1.5'][p, k] += float((t > 1.5).float().mean())
                    acc[c]['frac_lt0.5'][p, k] += float((t < 0.5).float().mean())
                    acc[c]['min'][p, k] += float(t.min())
                    acc[c]['max'][p, k] += float(t.max())
            if ci == 0 and it < 5:
                sum_check.append(float(sum(g[(m, 0)] for m in apply_idx).mean()))
        if it % 20 == 0:
            print(f'[gate] {it + 1}/{len(picked)}', flush=True)
n = len(picked)
out = {'cfg': a.cfg, 'ckpt': a.model_path, 'ckpt_md5': hashlib.md5(open(a.model_path, 'rb').read()).hexdigest(),
       'eval_image_size': cfg['EVAL']['IMAGE_SIZE'], 'split': a.split, 'n_images': n, 'modals': names,
       'apply_modals': [names[i] for i in apply_idx], 'alpha_k': alpha, 'sensor_axis_sum_k0(first5)': sum_check,
       'stats': {c: {k: (v / n).round(4).tolist() for k, v in d.items()} for c, d in acc.items()}}
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(out, open(Path(a.out) / 'gate_stats.json', 'w'), indent=1, ensure_ascii=False)
an = out['apply_modals']
print('alpha_k', [round(x, 4) for x in alpha], 'sum_check', [round(x, 3) for x in sum_check])
for c in conds:
    print(f'== {c}  (행 = 센서, 열 = 지점 k0..k3; 게이트 평균 | 위치별 표준편차)')
    for p, nm in enumerate(an):
        print(f"  {nm:6s} " + ' '.join(f"{out['stats'][c]['mean'][p][k]:.3f}" for k in range(4)) + '  |  '
              + ' '.join(f"{out['stats'][c]['pos_std'][p][k]:.3f}" for k in range(4)))
print('GATE_STATS_DONE')
