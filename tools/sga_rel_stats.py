#!/usr/bin/env python3
"""SGA 신뢰도·혼합·게이트 통계. sga_gate_stats.py 와 같은 CLI."""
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


def main():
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
    device = torch.device(cfg.get('DEVICE', 'cpu'))
    valmod.setup_cudnn()
    model = valmod.load_model(cfg, Path(a.model_path), device)
    model.eval()
    core = model.module if hasattr(model, 'module') else model
    sga = getattr(core.encoder, 'sga', None)
    if sga is None or getattr(sga, 'rel_head', 'none') == 'none':
        print('REL_HEAD 가 없는 모델이다.', file=sys.stderr)
        return 2
    if sga.exchange != 'reliability' and sga.res_gate != 'reliability':
        # 신뢰도 stash 는 신뢰도가 forward 에 쓰일 때만 채워진다(EXCHANGE 또는 RES_GATE 가 reliability).
        print('신뢰도가 forward 에 쓰이지 않는 구성이다(EXCHANGE · RES_GATE 가 reliability 가 아님).', file=sys.stderr)
        return 2
    params = {}
    for name in ('rel_sharp', 'rel_self_bias', 'rel_gate_sharp', 'alpha'):
        value = getattr(sga, name, None)
        if value is not None:
            params[name] = [round(float(v), 4) for v in value.detach().float().cpu().flatten().tolist()]
    tf = valmod.get_val_augmentation(cfg['EVAL']['IMAGE_SIZE'], dataset_cfg=ds)
    dataset, _ = valmod.create_dataset(ds, a.split, tf, a.split, macvi=False, eval_day=False)
    names = list(ds['MODALS'])
    apply_idx = list(sga.apply_indices)
    sga.stash_guidance = True
    picked = np.unique(np.round(np.linspace(0, len(dataset)-1, a.n)).astype(int)).tolist()
    conds = [('clean', None, False)] + [(f'zero_{names[i]}', i, False) for i in range(len(names))] + [
        (f'half_{names[i]}', i, True) for i in range(len(names))]
    rows = {}
    with torch.no_grad():
        for ci, (cond, missing, half) in enumerate(conds):
            samples = []
            for idx in picked:
                base = [im.unsqueeze(0).to(device) for im in dataset[idx][0]]
                if missing is None:
                    x = base
                elif half:
                    x = [v.clone() for v in base]
                    x[missing][..., :x[missing].shape[-1]//2] = 0
                else:
                    x = zero_fill(base, (missing,))
                sga._reset_stash()
                model(x, multimask_output=True)
                rho = sga._last_rel
                if rho is None:
                    raise RuntimeError('신뢰도 stash 가 비어 있다.')
                prob = rho.sigmoid()
                sample = {'rel': {}}
                for p, sensor in enumerate(apply_idx):
                    v = prob[:, p]
                    item = {'mean': float(v.mean()), 'pos_std': float(v.flatten(-2).std(-1).mean())}
                    item['by_point'] = {}
                    for k in range(v.shape[1]):
                        vk = v[:, k]
                        rk = rho[:, p, k]
                        point = {'mean': float(vk.mean()), 'pos_std': float(vk.flatten(-2).std(-1).mean())}
                        point['logit_mean'] = float(rk.mean())
                        point['frac_ge6'] = float((rk >= 6.0).float().mean())
                        point['frac_le_neg6'] = float((rk <= -6.0).float().mean())
                        if half:
                            mid = vk.shape[-1]//2
                            point['masked_mean'] = float(vk[..., :mid].mean())
                            point['visible_mean'] = float(vk[..., mid:].mean())
                        item['by_point'][f'k{k}'] = point
                    if half:
                        mid = v.shape[-1]//2
                        item['masked_mean'] = float(v[..., :mid].mean())
                        item['visible_mean'] = float(v[..., mid:].mean())
                    sample['rel'][names[sensor]] = item
                if sga.exchange == 'reliability':
                    sample['mix'] = {}
                    for (sensor, k), weights in sga._last_mixw.items():
                        ps = apply_idx.index(sensor)
                        item = {'self_mean': float(weights[:, ps].mean())}
                        if missing in apply_idx:
                            item['missing_source_mean'] = float(weights[:, apply_idx.index(missing)].mean())
                        sample['mix'][f'{names[sensor]}:k{k}'] = item
                if sga.res_gate == 'reliability':
                    sample['gate'] = {}
                    for (sensor, k), gate in sga._last_gate.items():
                        v = gate.flatten()
                        sample['gate'][f'{names[sensor]}:k{k}'] = {
                            'mean': float(v.mean()), 'pos_std': float(v.std()),
                            'frac_gt1.5': float((v > 1.5).float().mean()),
                            'frac_lt0.5': float((v < 0.5).float().mean()),
                            'min': float(v.min()), 'max': float(v.max())}
                samples.append(sample)
            def average(items):
                if isinstance(items[0], dict):
                    return {key: average([item[key] for item in items]) for key in items[0]}
                return round(sum(items)/len(items), 4)
            rows[cond] = average(samples)
            print(f'[rel] {ci+1}/{len(conds)} {cond}', flush=True)
    out = {'cfg': a.cfg, 'ckpt': a.model_path,
           'ckpt_md5': hashlib.md5(Path(a.model_path).read_bytes()).hexdigest(),
           'split': a.split, 'n_images': len(picked), 'modals': names,
           'apply_modals': [names[i] for i in apply_idx], 'stats': rows,
           'params': params}
    path = Path(a.out)
    path.mkdir(parents=True, exist_ok=True)
    (path/'rel_stats.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    lines = ['# SGA 신뢰도 통계', '', '| 조건 | 센서 | 평균 σ(ρ) | 위치 표준편차 | 가린 쪽 | 보이는 쪽 |',
             '|---|---|---:|---:|---:|---:|']
    for cond, data in rows.items():
        for sensor, v in data['rel'].items():
            lines.append(f"| {cond} | {sensor} | {v['mean']:.4f} | {v['pos_std']:.4f} | {v.get('masked_mean', '')} | {v.get('visible_mean', '')} |")
        lines += ['', f'## {cond}: 지점별 신뢰도', '',
                  '| 센서 | 지점 | 평균 σ(ρ) | 위치 표준편차 | 가린 쪽 | 보이는 쪽 | 로짓 평균 | ρ ≥ 6 비율 | ρ ≤ −6 비율 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for sensor, v in data['rel'].items():
            for k, point in v['by_point'].items():
                lines.append(f"| {sensor} | {k} | {point['mean']:.4f} | {point['pos_std']:.4f} | {point.get('masked_mean', '')} | {point.get('visible_mean', '')} | {point['logit_mean']:.4f} | {point['frac_ge6']:.4f} | {point['frac_le_neg6']:.4f} |")
        for section in ('mix', 'gate'):
            if section in data:
                lines += ['', f'## {cond}: {section}', '', '| 지점·센서 | ' + ' | '.join(next(iter(data[section].values())).keys()) + ' |',
                          '|---|' + '---:|'*len(next(iter(data[section].values())))]
                for key, values in data[section].items():
                    lines.append('| ' + key + ' | ' + ' | '.join(str(v) for v in values.values()) + ' |')
    lines += ['', '## 학습된 스칼라 (삽입 지점 순서)', '', '| 이름 | 값 |', '|---|---|']
    for name, values in params.items():
        lines.append(f"| {name} | {', '.join(str(v) for v in values)} |")
    (path/'rel_stats.md').write_text('\n'.join(lines) + '\n')
    print('REL_STATS_DONE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
