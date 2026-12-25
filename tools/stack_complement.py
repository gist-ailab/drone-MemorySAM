"""[DRN-261225-01] 다시 읽기 교차 측정 — 기준 예측에 다른 모델 출력을 덧붙여 본다.

기준 모델(4센서 또는 LiDAR 단독 ReliaDINO)의 logits 만으로 다시 읽은 점수와, 거기에
추가 모델(단독 인코더 또는 다른 ReliaDINO)의 출력을 덧붙여 다시 읽은 점수의 차이를
val 안의 영상 단위 교차 검증으로 잰다. 차이가 양이면 추가 모델이 기준 예측에 없는
정보를 담고 있다는 뜻이다. 대조(@null)는 다른 영상의 출력을 붙여, 차원이 는 것만으로
생기는 차이를 뺀다.

실행:
  PYTHONPATH=semseg/models/sam2:. python tools/stack_complement.py \
      --base-cfg <cfg> --base-ckpt <ckpt> \
      --extra sa=standalone:<last.pth> --root /mnt/SSD2/dset/MUSES --out <out.json>
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

# PYTHONPATH 없이도 돌도록 저장소 루트와 sam2 를 sys.path 앞에 둔다(diag_muses_rect_eval.py 와 같은 방식).
_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / 'semseg' / 'models' / 'sam2'), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from semseg.augmentations_mm import get_val_augmentation
from semseg.datasets.muses import MUSES
from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
from tools.sparse_standalone_common import (cond_of, make_folds, null_partner,
                                            miou_from_conf, add_conf, NC_DEFAULT)

NC = NC_DEFAULT
_CELLS = [f'{w}_{t}' for w in ('clear', 'fog', 'rain', 'snow') for t in ('day', 'night')]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-cfg', required=True)
    ap.add_argument('--base-ckpt', required=True)
    ap.add_argument('--base-sparse-off', action='store_true')
    ap.add_argument('--extra', action='append', default=[],
                    help='name=standalone:<last.pth> 또는 name=reliadino:<cfg>:<ckpt>[:sparse_off]')
    ap.add_argument('--root', required=True)
    ap.add_argument('--side', type=int, default=1024)
    ap.add_argument('--px-stride', type=int, default=2)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=16384)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dump', default=None,
                    help='화소 자료를 npz 로 저장(기준 logits · 라벨 · 겹 · 조건 · 추가 모델의 logits 격자). 도구 보정용')
    ap.add_argument('--gather-only', action='store_true',
                    help='다시 읽기 학습을 건너뛰고 자료만 모은다(--dump 와 함께 쓴다)')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    return ap.parse_args()


# ── 격자 보조 ────────────────────────────────────────────────────────────────
def grid_from_map(M: torch.Tensor, s: int) -> torch.Tensor:
    """M(C, side/4, side/4) → 격자 [s//2::s, s//2::s] 화소 → (Hs*Ws, C)."""
    g = M[:, s // 2::s, s // 2::s]
    return g.reshape(g.shape[0], -1).T.contiguous()


def label_grid(g: torch.Tensor, s: int) -> torch.Tensor:
    """라벨 g(side,side) → g[2::4,2::4] → 같은 격자 → (Hs*Ws,)."""
    gg = g[2::4, 2::4]
    gg = gg[s // 2::s, s // 2::s]
    return gg.reshape(-1)


# ── 모델 로더 ────────────────────────────────────────────────────────────────
def _load_reliadino(cfg_path, ckpt_path, device):
    import val as V
    cfg = yaml.safe_load(open(cfg_path))
    cfg['MODEL']['RESUME_ENABLE'] = False
    net = V.load_model(cfg, Path(ckpt_path), device).eval()
    return net, copy.deepcopy(cfg['DATASET'])


def _reliadino_logits(net, x_list, side, sparse_off, device):
    if sparse_off and hasattr(net, 'encoder'):
        net.encoder._sparse_skip = True
    L = net(x_list, multimask_output=True)[0][0].float()         # (19, h, w)
    if sparse_off and hasattr(net, 'encoder'):
        net.encoder._sparse_skip = False
    return F.interpolate(L[None], size=(side // 4, side // 4),
                         mode='bilinear', align_corners=False)[0]  # (19, side/4, side/4)


def _standalone_out(model, x0, side):
    out = model(x0)
    L = out['logits'].float()
    if L.shape[-2:] != (side // 4, side // 4):
        L = F.interpolate(L, size=(side // 4, side // 4), mode='bilinear', align_corners=False)
    feat = F.interpolate(out['feat'].float(), size=(side // 4, side // 4),
                         mode='bilinear', align_corners=False)
    return torch.cat([L, feat], 1)[0]                             # (19+C, side/4, side/4)


def _make_dataset(dcfg, root, side, split='val'):
    dcfg = copy.deepcopy(dcfg)
    dcfg['ROOT'] = root
    proj = dcfg.get('PROJ_DIR', 'projected_to_rgb')
    tf = get_val_augmentation([side, side], dataset_cfg=dcfg)
    return MUSES(root, split, tf, dcfg['MODALS'], proj_dir=proj)


# ── 다시 읽기 교차 검증 핵심(합성 자료로도 호출) ─────────────────────────────
def run_variant(X, y, fold, cell, folds, seeds, steps, batch, device):
    """특징 X(N,D) 로 라벨 y 를 영상겹 CV 로 예측해 mIoU·낮·밤·조건8·클래스별을 돌려준다."""
    dev = torch.device(device)
    y = y.long()
    fold = np.asarray(fold)
    cell = np.asarray(cell)
    tod = np.array([c.split('_')[1] for c in cell])
    per_seed = {'miou': [], 'day': [], 'night': [],
                'cond8': {c: [] for c in _CELLS}, 'per_class': {j: [] for j in range(NC)}}
    for seed in range(seeds):
        torch.manual_seed(seed)
        preds = torch.empty(len(y), dtype=torch.long)
        for f in range(folds):
            tr = torch.from_numpy(fold != f)
            te = torch.from_numpy(fold == f)
            if int(te.sum()) == 0:
                continue
            Xtr = X[tr].to(dev).float()
            ytr = y[tr].to(dev)
            mu = Xtr.mean(0)
            sd = Xtr.std(0).clamp_min(1e-4)
            net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(),
                                nn.Linear(256, NC)).to(dev)
            op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps)
            with torch.enable_grad():
                for _ in range(steps):
                    ix = torch.randint(len(Xtr), (min(batch, len(Xtr)),), device=dev)
                    loss = F.cross_entropy(net((Xtr[ix] - mu) / sd), ytr[ix])
                    op.zero_grad()
                    loss.backward()
                    op.step()
                    sch.step()
            with torch.no_grad():
                Xte = X[te].to(dev).float()
                p = torch.cat([net((c - mu) / sd).argmax(1) for c in Xte.split(65536)])
            preds[te] = p.cpu()
        # 혼동 행렬 집계.
        def conf_of(mask):
            c = np.zeros((NC, NC), np.int64)
            if mask.any():
                add_conf(c, y[mask], preds[mask])
            return c
        allm = np.ones(len(y), bool)
        per_seed['miou'].append(miou_from_conf(conf_of(allm)))
        per_seed['day'].append(miou_from_conf(conf_of(tod == 'day')))
        per_seed['night'].append(miou_from_conf(conf_of(tod == 'night')))
        for c in _CELLS:
            per_seed['cond8'][c].append(miou_from_conf(conf_of(cell == c)))
        cf = conf_of(allm)
        for j in range(NC):
            denom = max(1, cf[j].sum() + cf[:, j].sum() - cf[j, j])
            per_seed['per_class'][j].append(100 * float(cf[j, j] / denom))

    def ms(a):
        return [round(float(np.mean(a)), 3), round(float(np.std(a)), 3)]
    return {'miou': ms(per_seed['miou']), 'day': ms(per_seed['day']),
            'night': ms(per_seed['night']),
            'cond8': {c: ms(per_seed['cond8'][c]) for c in _CELLS},
            'per_class': {str(j): ms(per_seed['per_class'][j]) for j in range(NC)}}


def _delta(variant, base):
    return {'miou': round(variant['miou'][0] - base['miou'][0], 3),
            'day': round(variant['day'][0] - base['day'][0], 3),
            'night': round(variant['night'][0] - base['night'][0], 3)}


def parse_extra(spec):
    name, rest = spec.split('=', 1)
    parts = rest.split(':')
    kind = parts[0]
    if kind == 'standalone':
        return {'name': name, 'kind': 'standalone', 'path': parts[1]}
    if kind == 'reliadino':
        return {'name': name, 'kind': 'reliadino', 'cfg': parts[1], 'ckpt': parts[2],
                'sparse_off': (len(parts) > 3 and parts[3] == 'sparse_off')}
    raise ValueError(f"--extra kind 은 standalone·reliadino 여야 한다: {spec}")


@torch.no_grad()
def gather_base(net, dcfg, args, device):
    """기준 모델을 돌려 valid 화소의 logits·라벨·조건·격자위치를 영상별로 모은다."""
    ds = _make_dataset(dcfg, args.root, args.side)
    n = len(ds) if not args.limit else min(args.limit, len(ds))
    s = args.px_stride
    base_valid, ys, cells, valid_pos, files, head3 = [], [], [], [], [], []
    for i in range(n):
        smp = ds[i]
        x = [t[None].float().to(device) for t in smp[0]]
        g = torch.as_tensor(np.asarray(smp[1])).long().to(device)
        L = _reliadino_logits(net, x, args.side, args.base_sparse_off, device)
        Lg = grid_from_map(L, s).cpu()                           # (Hs*Ws, 19)
        yg = label_grid(g, s).cpu()
        if i < 3:
            head3.append(yg.clone())
        v = (yg != 255)
        base_valid.append(Lg[v].half())
        ys.append(yg[v])
        pos = v.nonzero(as_tuple=False).squeeze(1)
        valid_pos.append(pos)
        w, tod = cond_of(ds.files[i])
        cells.append(f'{w}_{tod}')
        files.append(ds.files[i])
    return {'base_valid': base_valid, 'y': ys, 'cell': cells, 'valid_pos': valid_pos,
            'files': files, 'n': n, 'label_head3': head3, 'px_stride': s}


@torch.no_grad()
def gather_extra(prov, root, side, px_stride, n, device, base_files, base_head3):
    """추가 모델을 돌려 영상별 격자 전체 출력(Hs*Ws, dim)과 logits argmax 를 모은다."""
    if prov['kind'] == 'standalone':
        ck = torch.load(prov['path'], map_location='cpu', weights_only=False)
        model = StandaloneSparseSeg(ck['arm'], num_classes=ck.get('num_classes', NC))
        model.load_state_dict(ck['state_dict'])
        model.eval().to(device)
        dcfg = ck['dataset_cfg']
    else:
        model, dcfg = _load_reliadino(prov['cfg'], prov['ckpt'], device)
    ds = _make_dataset(dcfg, root, side, 'val')
    if [Path(f).stem for f in ds.files[:len(base_files)]] != [Path(f).stem for f in base_files]:
        raise ValueError(f"추가 모델 {prov['name']} 의 파일 목록이 기준과 다르다.")
    s = px_stride
    full, logit_argmax = [], []
    for i in range(n):
        smp = ds[i]
        x = [t[None].float().to(device) for t in smp[0]]
        # 첫 3장 라벨이 기준과 같은지 확인(전처리가 달라도 라벨은 불변이어야 한다).
        if i < 3:
            yg = label_grid(torch.as_tensor(np.asarray(smp[1])).long(), s)
            if not torch.equal(yg, base_head3[i]):
                raise ValueError(f"추가 모델 {prov['name']} 의 {i}번째 라벨이 기준과 다르다.")
        if prov['kind'] == 'standalone':
            M = _standalone_out(model, x[0], side)
        else:
            L = _reliadino_logits(model, x, side, prov['sparse_off'], device)
            M = L
        Mg = grid_from_map(M, s).cpu()                           # (Hs*Ws, dim)
        full.append(Mg.half())
        logit_argmax.append(Mg[:, :NC].argmax(1))
    del model
    return full, logit_argmax


def main():
    args = parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(4)
    device = torch.device(args.device)

    base_net, base_dcfg = _load_reliadino(args.base_cfg, args.base_ckpt, device)
    base = gather_base(base_net, base_dcfg, args, device)
    del base_net
    n = base['n']
    files = base['files']
    folds = make_folds(files, k=args.folds, seed=0)
    partner = null_partner(files, seed=0)

    # 영상별 fold·cell 을 valid 화소로 펼친다.
    nv = [len(v) for v in base['y']]
    y_all = torch.cat(base['y'])
    fold_pix = np.concatenate([np.full(nv[i], folds[i]) for i in range(n)])
    cell_pix = np.concatenate([np.full(nv[i], base['cell'][i], dtype=object) for i in range(n)]).astype(str)
    base_feat = torch.cat([b.float() for b in base['base_valid']])
    base_argmax = base_feat.argmax(1)

    kw = dict(folds=args.folds, seeds=args.seeds, steps=args.steps,
              batch=args.batch, device=args.device)
    results = {}
    raw = {'base': round(miou_from_conf(_conf(y_all, base_argmax)), 3)}
    complement = {}
    delta_vs_null = {}

    def dump():
        deltas = {k: _delta(results[k], results['base']) for k in results if k != 'base'}
        out = {'n_images': n, 'px_stride': args.px_stride, 'tokens': int(len(y_all)),
               'variants': results, 'delta': deltas, 'delta_vs_null': delta_vs_null,
               'raw_argmax_miou': raw, 'complement': complement}
        json.dump(out, open(args.out, 'w'), indent=1)
        _write_md(Path(args.out).with_suffix('.md'), out)
        return out

    def record(vname, X):
        # 변형 하나를 측정하고, mIoU 와 base 대비 차이를 한 줄 출력한 뒤 JSON 을 덮어쓴다.
        results[vname] = run_variant(X, y_all, fold_pix, cell_pix, **kw)
        r = results[vname]
        if vname == 'base':
            print(f"[VARIANT] base mIoU={r['miou'][0]:.2f} 낮={r['day'][0]:.2f} 밤={r['night'][0]:.2f}", flush=True)
        else:
            d = _delta(r, results['base'])
            print(f"[VARIANT] {vname} mIoU={r['miou'][0]:.2f} (Δ{d['miou']:+.2f}) "
                  f"낮={r['day'][0]:.2f}(Δ{d['day']:+.2f}) 밤={r['night'][0]:.2f}(Δ{d['night']:+.2f})",
                  flush=True)
        dump()

    # [보정용 저장] 기준 logits(valid 화소) · 라벨 · 영상별 겹 · 조건 · valid 위치. 추가 모델은 아래에서 더한다.
    dumpd = None
    if args.dump:
        dumpd = {'base': base_feat.half().numpy(), 'y': y_all.numpy().astype(np.uint8),
                 'nv': np.asarray(nv, np.int64),
                 'valid_pos': torch.cat(base['valid_pos']).numpy().astype(np.int32),
                 'files': np.asarray([str(f) for f in files]), 'fold': np.asarray(folds, np.int16),
                 'cell': np.asarray(base['cell']), 'partner': np.asarray(partner, np.int32),
                 'side': np.int32(args.side), 'px_stride': np.int32(args.px_stride)}

    if not args.gather_only:
        record('base', base_feat)

    extras = [parse_extra(e) for e in args.extra]
    for prov in extras:
        name = prov['name']
        print(f"[VARIANT] gather extra {name}", flush=True)
        full, logit_argmax = gather_extra(prov, args.root, args.side, args.px_stride,
                                          n, device, files, base['label_head3'])
        if dumpd is not None:
            # 영상별 격자 전체의 logits 부분만 저장한다(n, 격자, 19). 대조 짝을 바꿔 가며 보정할 수 있게.
            dumpd['full_' + name] = torch.stack([f[:, :NC] for f in full]).numpy()
            np.savez(args.dump, **dumpd)
            print(f"[DUMP] {name} → {args.dump}", flush=True)
        if args.gather_only:
            del full, logit_argmax
            continue
        # base+name: 같은 영상의 추가 출력을 valid 위치에서 뽑아 붙인다.
        extra_same = torch.cat([full[i][base['valid_pos'][i]].float() for i in range(n)])
        extra_null = torch.cat([full[partner[i]][base['valid_pos'][i]].float() for i in range(n)])
        extra_argmax = torch.cat([logit_argmax[i][base['valid_pos'][i]] for i in range(n)])

        record(f'base+{name}', torch.cat([base_feat, extra_same], 1))
        record(f'base+{name}@null', torch.cat([base_feat, extra_null], 1))

        # 대조를 뺀 이득 = (base+name 의 delta) - (base+name@null 의 delta). 판정에 쓴다.
        d_same = _delta(results[f'base+{name}'], results['base'])
        d_null = _delta(results[f'base+{name}@null'], results['base'])
        dvn = {k: round(d_same[k] - d_null[k], 3) for k in ('miou', 'day', 'night')}
        delta_vs_null[name] = dvn
        print(f"[DELTA_VS_NULL] {name} 전체={dvn['miou']:+.2f} 낮={dvn['day']:+.2f} 밤={dvn['night']:+.2f}",
              flush=True)

        raw[name] = round(miou_from_conf(_conf(y_all, extra_argmax)), 3)
        bw = (base_argmax != y_all)
        bc = ~bw
        ew_right = (extra_argmax == y_all)
        complement[name] = {
            'base_wrong_extra_right': round(float((bw & ew_right).sum() / max(1, int(bw.sum()))), 4),
            'base_right_extra_wrong': round(float((bc & ~ew_right).sum() / max(1, int(bc.sum()))), 4),
        }
        dump()
        del full, logit_argmax, extra_same, extra_null

    if dumpd is not None:
        np.savez(args.dump, **dumpd)
    if not args.gather_only:
        dump()
    print('STACK_DONE', flush=True)


def _conf(y, p):
    c = np.zeros((NC, NC), np.int64)
    add_conf(c, y, p)
    return c


def _write_md(path, out):
    dvn_all = out.get('delta_vs_null', {})
    lines = [f"# stack_complement — n={out['n_images']} px_stride={out['px_stride']} "
             f"tokens={out['tokens']}", '',
             '| 변형 | mIoU | 낮 | 밤 | Δ전체 | Δ낮 | Δ밤 | 대조를 뺀 이득(전체/낮/밤) |',
             '|---|---|---|---|---|---|---|---|']
    for name, r in out['variants'].items():
        d = out['delta'].get(name, {})
        # 대조를 뺀 이득은 base+<name>(@null 아님) 행에만 채운다.
        dvn_cell = ''
        if name.startswith('base+') and not name.endswith('@null'):
            key = name[len('base+'):]
            if key in dvn_all:
                v = dvn_all[key]
                dvn_cell = f"{v['miou']:+.2f}/{v['day']:+.2f}/{v['night']:+.2f}"
        lines.append(f"| {name} | {r['miou'][0]:.2f}±{r['miou'][1]:.2f} | "
                     f"{r['day'][0]:.2f} | {r['night'][0]:.2f} | "
                     f"{d.get('miou', 0):+.2f} | {d.get('day', 0):+.2f} | {d.get('night', 0):+.2f} | "
                     f"{dvn_cell} |")
    lines += ['', '## 원본 argmax mIoU(다시 읽지 않음)',
              '| 모델 | mIoU |', '|---|---|']
    for k, v in out['raw_argmax_miou'].items():
        lines.append(f"| {k} | {v:.2f} |")
    lines += ['', '## 보완도(기준 대비)',
              '| 추가 모델 | 기준틀림∩추가맞음 | 기준맞음∩추가틀림 |', '|---|---|---|']
    for k, v in out['complement'].items():
        lines.append(f"| {k} | {v['base_wrong_extra_right']:.3f} | {v['base_right_extra_wrong']:.3f} |")
    path.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
