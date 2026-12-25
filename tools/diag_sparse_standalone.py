"""[DRN-261225-01] 단독 인코더 진단 — 유효 차원·토큰 구분력, 블록 24 토큰에 붙였을 때의 변화.

`ref/enc_diag2.py` 의 probe 갈래를 일반화한다. 단독 학습한 인코더들의 feat16 토큰이
그 칸의 클래스를 얼마나 담는지를 (1) 유효 차원, (2) 2층 분류기 mIoU 로 재고, 같은
구조의 무작위 초기화 모델·원본 화소·좌표와 견준다. LiDAR 단독 ReliaDINO 모델을 주면
그 모델의 블록 6·24 토큰(인코더 끔) 및 블록 24 ⊕ 인코더 특징의 구분력도 잰다.

실행:
  PYTHONPATH=semseg/models/sam2:. python tools/diag_sparse_standalone.py \
      --standalone A=<A/last.pth> --standalone B=<B/last.pth> \
      --root /mnt/SSD2/dset/MUSES --out <out.json>
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

# PYTHONPATH 없이도 돌도록 저장소 루트와 sam2 를 sys.path 앞에 둔다(diag_muses_rect_eval.py 와 같은 방식).
_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / 'semseg' / 'models' / 'sam2'), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from semseg.augmentations_mm import get_val_augmentation
from semseg.datasets.muses import MUSES
from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
from tools.sparse_standalone_common import (token_labels, feat_stats, fit_probe,
                                            raw_tokens, pos_tokens, NC_DEFAULT)

NC = NC_DEFAULT
_RAND_BASE = {'A': 'A', 'A_rand': 'A', 'B': 'B', 'C': 'B'}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--standalone', action='append', default=[],
                    help='name=<last.pth> (여러 번)')
    ap.add_argument('--root', required=True)
    ap.add_argument('--side', type=int, default=1024)
    ap.add_argument('--n-train', type=int, default=100)
    ap.add_argument('--n-val', type=int, default=100)
    ap.add_argument('--lidar-cfg', default=None)
    ap.add_argument('--lidar-ckpt', default=None)
    ap.add_argument('--probe-steps', type=int, default=2000)
    ap.add_argument('--probe-batch', type=int, default=8192)
    ap.add_argument('--probe-seeds', type=int, default=2)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    return ap.parse_args()


def _sparse_cfg_sig(dcfg):
    return (tuple(dcfg.get('MODALS', [])), dcfg.get('PROJ_DIR', 'projected_to_rgb'),
            str(dcfg.get('SPARSE_RESAMPLE', 'none')), tuple(dcfg.get('SPARSE_KEYS', []) or []))


def load_standalone(spec, device):
    name, path = spec.split('=', 1)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    arm = ck['arm']
    nc = ck.get('num_classes', NC)
    model = StandaloneSparseSeg(arm, num_classes=nc)
    model.load_state_dict(ck['state_dict'])
    model.eval().to(device)
    return name, arm, model, ck['dataset_cfg']


def main():
    args = parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(4)
    device = torch.device(args.device)
    if not args.standalone:
        raise ValueError("--standalone name=<last.pth> 를 하나 이상 줘야 한다.")

    names, models, dcfgs = [], {}, []
    arms = {}
    for spec in args.standalone:
        name, arm, model, dcfg = load_standalone(spec, device)
        names.append(name)
        models[name] = model
        arms[name] = arm
        dcfgs.append(dcfg)
    sig0 = _sparse_cfg_sig(dcfgs[0])
    for dcfg in dcfgs[1:]:
        if _sparse_cfg_sig(dcfg) != sig0:
            raise ValueError("단독 모델들의 dataset_cfg 가 MODALS·PROJ_DIR·"
                             "SPARSE_RESAMPLE·SPARSE_KEYS 에서 다르다.")
    dataset_cfg = copy.deepcopy(dcfgs[0])
    dataset_cfg['ROOT'] = args.root
    modals = dataset_cfg['MODALS']
    proj_dir = dataset_cfg.get('PROJ_DIR', 'projected_to_rgb')
    side = args.side
    h = side // 16
    tf = lambda: get_val_augmentation([side, side], dataset_cfg=dataset_cfg)

    # 같은 구조의 무작위 초기화 모델(base arm 당 하나, torch.manual_seed(0)).
    rand_models = {}
    for arm in set(arms.values()):
        base = _RAND_BASE[arm]
        if base not in rand_models:
            torch.manual_seed(0)
            rand_models[base] = StandaloneSparseSeg(base, num_classes=NC).eval().to(device)

    # LiDAR 단독 ReliaDINO 모델(선택) — 블록 6·24 토큰(인코더 끔).
    lidar_net = None
    want_blocks = [6, 24]
    hook_store = {}
    if args.lidar_cfg and args.lidar_ckpt:
        import val as V
        lcfg = yaml.safe_load(open(args.lidar_cfg))
        if _sparse_cfg_sig(lcfg['DATASET']) != sig0:
            raise ValueError("--lidar-cfg 의 DATASET 이 단독 모델의 dataset_cfg 와 "
                             "MODALS·PROJ_DIR·SPARSE_RESAMPLE·SPARSE_KEYS 에서 다르다.")
        lcfg['MODEL']['RESUME_ENABLE'] = False
        lidar_net = V.load_model(lcfg, Path(args.lidar_ckpt), device).eval()
        enc = lidar_net.encoder
        enc._sparse_skip = True

        def mk(j):
            def hook(_m, _i, o):
                hook_store[j] = (o[0] if isinstance(o, tuple) else o)[0]
            return hook
        for j in want_blocks:
            enc.backbone.blocks[j - 1].register_forward_hook(mk(j))

    @torch.no_grad()
    def collect(split, n):
        ds = MUSES(args.root, split, tf(), modals, proj_dir=proj_dir)
        idx = random.sample(range(len(ds)), n)
        feats = {}        # key -> list[(tokens_ok, )]
        ys = []
        stat_acc = {name: [] for name in names}
        n_tok = (side // 16) ** 2
        for i in idx:
            s = ds[i]
            x = [t[None].float().to(device) for t in s[0]]
            g = torch.as_tensor(np.asarray(s[1])).long().to(device)
            y, ok = token_labels(g, h, NC)
            ys.append(y[ok].cpu())

            def put(key, tok):
                feats.setdefault(key, []).append(tok[ok].half().cpu())

            # 단독 모델 feat16.
            model_f16 = {}
            for name in names:
                f16 = models[name](x[0])['feat16'][0].flatten(1).T.float()   # (h*w, C16)
                model_f16[name] = f16
                put(f'sa:{name}', f16)
                if split == 'val':
                    stat_acc[name].append(feat_stats(f16))
            # 같은 구조 무작위 초기화.
            model_rand_f16 = {}
            for name in names:
                rf = rand_models[_RAND_BASE[arms[name]]](x[0])['feat16'][0].flatten(1).T.float()
                model_rand_f16[name] = rf
                put(f'sa_rand:{name}', rf)
            # 공통 기준.
            put('raw', raw_tokens(x[0], 16))
            put('pos', pos_tokens(h, h, device=device))
            # LiDAR ReliaDINO 블록 토큰 + 결합.
            if lidar_net is not None:
                hook_store.clear()
                lidar_net(x, multimask_output=True)
                blk = {j: hook_store[j][-n_tok:].float() for j in want_blocks}
                put('b6', blk[6])
                put('b24', blk[24])
                for name in names:
                    put(f'b24+sa:{name}', torch.cat([blk[24], model_f16[name]], 1))
                    # 대조: 블록 24 에 같은 구조의 무작위 초기화 특징을 붙임.
                    put(f'b24+sa_rand:{name}', torch.cat([blk[24], model_rand_f16[name]], 1))
        feats = {k: torch.cat(v) for k, v in feats.items()}
        y = torch.cat(ys)
        stat = {name: (torch.tensor(stat_acc[name]).mean(0).tolist() if stat_acc[name] else None)
                for name in names}
        return feats, y, stat

    random.seed(0)
    Xt, yt, _ = collect('train', args.n_train)
    Xv, yv, stat_val = collect('val', args.n_val)

    R = {'side': side, 'n_images': [args.n_train, args.n_val],
         'tokens': [int(len(yt)), int(len(yv))],
         'feat_stats_const_effrank_dead': stat_val, 'probe': {}}

    # 어떤 키를 어떤 분류기로 재는지.
    pkw = dict(steps=args.probe_steps, batch=args.probe_batch,
               seeds=args.probe_seeds, device=args.device)
    mlp_keys = [f'sa:{n}' for n in names] + [f'sa_rand:{n}' for n in names] + ['raw', 'pos']
    both_keys = []
    if lidar_net is not None:
        both_keys += ['b6', 'b24']
        for n in names:
            both_keys += [f'b24+sa:{n}', f'b24+sa_rand:{n}']

    for key in mlp_keys:
        R['probe'][key] = [round(v, 2) for v in fit_probe(
            Xt[key], yt, Xv[key], yv, kind='mlp', **pkw)]
        print(key, R['probe'][key], flush=True)
    for key in both_keys:
        R['probe'][key] = [round(v, 2) for v in fit_probe(
            Xt[key], yt, Xv[key], yv, kind='mlp', **pkw)]
        print(key, R['probe'][key], flush=True)
        R['probe'][key + '@lin'] = [round(v, 2) for v in fit_probe(
            Xt[key], yt, Xv[key], yv, kind='linear', **pkw)]
        print(key + '@lin', R['probe'][key + '@lin'], flush=True)

    json.dump(R, open(args.out, 'w'), indent=1)
    print('DIAG_DONE', flush=True)


if __name__ == '__main__':
    main()
