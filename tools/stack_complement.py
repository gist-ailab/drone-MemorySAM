"""[DRN-261225-01] 다시 읽기 교차 측정 — 기준 예측에 다른 모델 출력을 덧붙여 본다.

기준 모델(4센서 또는 LiDAR 단독 ReliaDINO)의 class logits 만 다시 읽어 얻은 점수와,
거기에 추가 모델(단독 인코더 또는 다른 ReliaDINO)의 class logits 를 덧붙여 다시 읽은
점수의 차이를 val 안에서 잰다. 차이가 양이면 추가 모델이 기준 예측에 없는 정보를 담고
있다는 뜻이다. 대조(@null)는 다른 녹화의 출력을 붙여, 차원이 는 것만으로 생기는 차이를
뺀다.

읽기 방식:
  raw    : 기준 logits 의 argmax(학습 없음, 기준값)
  wsel   : 비중 격자에서 학습 겹 mIoU 가 가장 높은 w 를 골라 argmax(B + w*E)(학습 없음)
  mix    : out   = s*B + a*E            (s·a 스칼라 2개)
  mixc   : out_c = s*B_c + a_c*E_c      (s 1개 + 클래스별 비중 19개)
  mlp    : out   = MLP([z(B), E])       (기준 logits 를 고정하지 않는 옛 방식)
추가 logits(E)는 wsel·mix·mixc 에서 표준화하지 않고 그대로 쓴다. 클래스별 표준화는 그 모델의
클래스 사전 확률을 지워, 같은 구조 다른 시드를 붙여도 이득을 못 잡는 결함이 있어서다. mlp 만
기준 B 를 표준화해 넣는다. 겹은 녹화 단위(기본), 대조 짝은 다른 녹화의 영상(기본)에서 고른다.

실행(모델에서 자료 모으기 + 읽기):
  PYTHONPATH=semseg/models/sam2:. python tools/stack_complement.py \
      --base-cfg <cfg> --base-ckpt <ckpt> \
      --extra sa=standalone:<last.pth> --root /mnt/SSD2/dset/MUSES --out <out.json>

실행(모은 자료만 저장, 읽기는 나중에):
  ... --dump <dump.npz> --gather-only

실행(저장한 자료로 읽기만, 모델 없이 CPU 로):
  python tools/stack_complement.py --from-dump <dump.npz> --out <out.json>
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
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

from tools.sparse_standalone_common import (cond_of, make_folds, null_partner,
                                            paired_boot, rec_of,
                                            miou_from_conf, NC_DEFAULT)

NC = NC_DEFAULT
_CELLS = [f'{w}_{t}' for w in ('clear', 'fog', 'rain', 'snow') for t in ('day', 'night')]
_READER_CHOICES = ['wsel', 'mix', 'mixc', 'mlp']
_WGRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]   # wsel 비중 격자


def parse_args():
    ap = argparse.ArgumentParser()
    # 모델에서 자료를 모을 때 필요(--from-dump 면 필요 없음 → required 를 풀고 아래에서 검사).
    ap.add_argument('--base-cfg')
    ap.add_argument('--base-ckpt')
    ap.add_argument('--base-sparse-off', action='store_true')
    ap.add_argument('--root')
    ap.add_argument('--extra', action='append', default=[],
                    help='모을 때: name=standalone:<last.pth> 또는 name=reliadino:<cfg>:<ckpt>[:sparse_off]. '
                         '--from-dump 면: 읽을 추가 모델 이름(= 뒤는 없어도 된다).')
    ap.add_argument('--from-dump', default=None,
                    help='모델을 읽지 않고 npz 에서 자료를 읽어 읽기만 한다(CPU).')
    ap.add_argument('--dump', default=None,
                    help='화소 자료를 npz 로 저장(기준 logits·라벨·겹·조건·추가 모델의 logits 격자). 도구 보정용')
    ap.add_argument('--gather-only', action='store_true',
                    help='다시 읽기를 건너뛰고 자료만 모은다(--dump 와 함께 쓴다)')
    ap.add_argument('--side', type=int, default=1024)
    ap.add_argument('--px-stride', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    # 읽기 설정.
    ap.add_argument('--readers', default='wsel,mix,mixc',
                    help=f'쉼표 목록, 선택지 {",".join(_READER_CHOICES)}')
    ap.add_argument('--fold-by', default='rec', choices=['image', 'rec'])
    ap.add_argument('--null', default='other_rec', choices=['same_cell', 'other_rec', 'shuffled'])
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--train-px', type=int, default=400000, help='겹마다 학습에 쓸 화소 수(0 이면 전부)')
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--steps', type=int, default=1500, help='mlp 학습 step(mix·mixc 는 300 고정, wsel 은 학습 없음)')
    ap.add_argument('--batch', type=int, default=16384, help='mlp 배치(mix·mixc 는 16384 고정)')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', required=True)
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
    import yaml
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


def _standalone_logits(model, x0, side):
    """단독 모델의 class logits 만 (19, side/4, side/4) 로 돌려준다(feat 는 쓰지 않는다)."""
    out = model(x0)
    L = out['logits'].float()
    if L.shape[-2:] != (side // 4, side // 4):
        L = F.interpolate(L, size=(side // 4, side // 4), mode='bilinear', align_corners=False)
    return L[0]


def _make_dataset(dcfg, root, side, split='val'):
    from semseg.augmentations_mm import get_val_augmentation
    from semseg.datasets.muses import MUSES
    dcfg = copy.deepcopy(dcfg)
    dcfg['ROOT'] = root
    proj = dcfg.get('PROJ_DIR', 'projected_to_rgb')
    tf = get_val_augmentation([side, side], dataset_cfg=dcfg)
    return MUSES(root, split, tf, dcfg['MODALS'], proj_dir=proj)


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


# ── 모델에서 자료 모으기 ─────────────────────────────────────────────────────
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
    """추가 모델을 돌려 영상별 격자 class logits (Hs*Ws, 19) 를 모은다(feat 는 쓰지 않는다)."""
    import yaml  # noqa: F401  (reliadino 로더가 안에서 쓴다)
    from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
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
    full = []
    for i in range(n):
        smp = ds[i]
        x = [t[None].float().to(device) for t in smp[0]]
        # 첫 3장 라벨이 기준과 같은지 확인(전처리가 달라도 라벨은 불변이어야 한다).
        if i < 3:
            yg = label_grid(torch.as_tensor(np.asarray(smp[1])).long(), s)
            if not torch.equal(yg, base_head3[i]):
                raise ValueError(f"추가 모델 {prov['name']} 의 {i}번째 라벨이 기준과 다르다.")
        if prov['kind'] == 'standalone':
            M = _standalone_logits(model, x[0], side)
        else:
            M = _reliadino_logits(model, x, side, prov['sparse_off'], device)
        Mg = grid_from_map(M, s).cpu()                           # (Hs*Ws, 19)
        full.append(Mg.half())
    del model
    return full


# ── 읽기(보정) 핵심: 기준 logits 를 고정하고 작은 보정만 학습한다 ────────────
def fit_predict_reader(reader, B, y, E, fold_pix, k=5, seed=0,
                       train_px=400000, wd=1e-2, steps=1500, batch=16384):
    """읽기 방식 reader 로 영상겹 교차검증 예측을 돌려준다(전부 CPU).

    B: 기준 class logits (P,19), y: 라벨 (P,), E: 추가 모델 logits (P,19) 또는 None,
    fold_pix: 화소별 겹 번호 (P,). 돌려주는 값은 (pred, w_picked). w_picked 는 wsel 이
    겹마다 고른 비중 w 의 리스트(다른 방식은 빈 리스트).

    wsel  : 학습 없음. 학습 겹 전체로 비중 격자의 mIoU 를 재고 가장 높은 w(동률이면 작은
            쪽)를 골라 남은 겹에 argmax(B + w*E) 를 적용한다(프로토타입과 같게 train-px
            추출 전 전체 화소로 고른다).
    mix   : out = s*B + a*E (s·a 2개), mixc: out_c = s*B_c + a_c*E_c (s 1개 + a 19개).
            둘 다 E 를 표준화하지 않는다. AdamW(lr 0.05) 300 step·배치 16384.
    mlp   : MLP([z(B), E]). B 는 학습 겹 통계로 표준화. AdamW(1e-3) steps·batch.
    """
    torch.manual_seed(seed)
    fold_pix = np.asarray(fold_pix)
    pred = torch.empty(len(y), dtype=torch.long)
    w_picked = []
    for f in range(k):
        tr = torch.from_numpy(np.where(fold_pix != f)[0])
        te = torch.from_numpy(np.where(fold_pix == f)[0])
        if len(te) == 0:
            continue
        if reader == 'wsel':
            # 학습 겹 전체로 고른다(train-px 추출 전). 0 이 들어 있어 도움이 안 되면 기준 그대로.
            best, bw = -1.0, 0.0
            for w in _WGRID:
                mm = float(np.nanmean(_ious(_confmat(y[tr], (B[tr] + w * E[tr]).argmax(1)))))
                if mm > best + 1e-9:
                    best, bw = mm, w
            pred[te] = (B[te] + bw * E[te]).argmax(1)
            w_picked.append(bw)
            continue
        if train_px and len(tr) > train_px:
            tr = tr[torch.randperm(len(tr))[:train_px]]
        Bt, yt = B[tr], y[tr]
        Et = None if E is None else E[tr]
        if E is not None:
            if reader in ('mix', 'mixc'):
                mu, sd = torch.zeros(NC), torch.ones(NC)   # 표준화 안 함(클래스 사전확률 보존)
            else:
                mu, sd = Et.mean(0), Et.std(0).clamp_min(1e-4)
            Et = (Et - mu) / sd
        mb, sb = Bt.mean(0), Bt.std(0).clamp_min(1e-4)
        if reader == 'mix':
            # 기준의 온도 s 와 추가의 비중 a.
            P = [nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))]
            fwd = lambda b, e: P[0] * b + P[1] * e
        elif reader == 'mixc':
            # 기준의 온도 1개 + 클래스별 비중 19개.
            P = [nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(NC))]
            fwd = lambda b, e: P[0] * b + P[1] * e
        elif reader == 'mlp':
            din = NC + (0 if E is None else NC)
            net = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, NC))
            P = list(net.parameters())

            def fwd(b, e, net=net, mb=mb, sb=sb):
                x = (b - mb) / sb if e is None else torch.cat([(b - mb) / sb, e], 1)
                return net(x)
        else:
            raise ValueError(f"읽기 방식: {reader}(선택지 {_READER_CHOICES})")
        st, lr, bs = ((300, 0.05, 16384) if reader in ('mix', 'mixc')
                      else (steps, 1e-3, batch))
        op = torch.optim.AdamW(P, lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, st)
        for _ in range(st):
            ix = torch.randint(len(tr), (bs,))
            loss = F.cross_entropy(fwd(Bt[ix], None if Et is None else Et[ix]), yt[ix])
            op.zero_grad()
            loss.backward()
            op.step()
            sch.step()
        with torch.no_grad():
            Ee = None if E is None else (E[te] - mu) / sd
            chunks = []
            for i in range(0, len(te), 262144):
                b = B[te][i:i + 262144]
                e = None if Ee is None else Ee[i:i + 262144]
                chunks.append(fwd(b, e).argmax(1))
            pred[te] = torch.cat(chunks)
    return pred, w_picked


def _ious(c):
    return np.array([c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i])
                     for i in range(NC)]) * 100


def _confmat(yy, pp):
    return np.bincount((yy.numpy() * NC + pp.numpy()), minlength=NC * NC).reshape(NC, NC)


def read_calibrate(*, base, y, nv, valid_pos, files, cell, full, side, px_stride, args):
    """모은 자료로 읽기 방식마다 변형을 재고 JSON·md 를 쓴다. gather·from-dump 공용."""
    torch.set_num_threads(args.threads)
    B = torch.as_tensor(np.asarray(base), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    vp = torch.as_tensor(np.asarray(valid_pos), dtype=torch.long)
    nv = np.asarray(nv, dtype=np.int64)
    n = len(files)
    off = np.concatenate([[0], np.cumsum(nv)])
    img = np.repeat(np.arange(n), nv)
    cell = [str(c) for c in cell]
    tod = np.array([c.split('_')[1] for c in cell])
    cell_pix = np.array(cell)[img]
    rec = [rec_of(f) for f in files]
    recs = sorted(set(rec))
    ridx = {r: i for i, r in enumerate(recs)}
    rid = np.array([ridx[r] for r in rec])
    rpx = torch.as_tensor(rid[img], dtype=torch.long)

    fold_img = np.asarray(make_folds(files, k=args.folds, seed=0, by=args.fold_by))
    fold_pix = fold_img[img]
    partner = null_partner(files, seed=0,
                           mode='same_cell' if args.null == 'same_cell' else 'other_rec')

    names = sorted(full.keys())
    print(f"영상 {n} 화소 {len(y)} 녹화 {len(recs)} 추가 {names} "
          f"fold_by={args.fold_by} null={args.null}", flush=True)

    def extra_px(name, use_partner, shuffle_pos):
        Fz = torch.as_tensor(np.asarray(full[name]), dtype=torch.float32)   # (n,G,19)
        src = partner if use_partner else list(range(n))
        out = []
        gg = torch.Generator().manual_seed(0)
        for i in range(n):
            pos = vp[off[i]:off[i + 1]]
            if shuffle_pos:
                pos = pos[torch.randperm(len(pos), generator=gg)]
            out.append(Fz[src[i]][pos])
        return torch.cat(out)

    def summarize(pred):
        r = {}
        for kk, mk in (('all', np.ones(len(y), bool)),
                       ('day', tod[img] == 'day'), ('night', tod[img] == 'night')):
            mkt = torch.from_numpy(mk)
            r[kk] = float(np.nanmean(_ious(_confmat(y[mkt], pred[mkt])))) if mk.any() else float('nan')
        r['per_class'] = _ious(_confmat(y, pred)).tolist()
        c8 = {}
        for c in _CELLS:
            mk = (cell_pix == c)
            mkt = torch.from_numpy(mk)
            c8[c] = float(np.nanmean(_ious(_confmat(y[mkt], pred[mkt])))) if mk.any() else float('nan')
        r['cond8'] = c8
        return r

    def conf_rec(pred):
        return np.bincount((rpx * NC * NC + y * NC + pred).numpy(),
                           minlength=len(recs) * NC * NC).reshape(len(recs), NC, NC)

    RAWP = B.argmax(1)
    raw = summarize(RAWP)
    raw_conf_rec = conf_rec(RAWP)

    # 원본 argmax mIoU · 보완도(기준 대비).
    raw_argmax_miou = {'base': round(raw['all'], 3)}
    complement = {}
    base_argmax = RAWP
    for name in names:
        ea = extra_px(name, False, False).argmax(1)
        raw_argmax_miou[name] = round(float(np.nanmean(_ious(_confmat(y, ea)))), 3)
        bw = (base_argmax != y)
        bc = ~bw
        er = (ea == y)
        complement[name] = {
            'base_wrong_extra_right': round(float((bw & er).sum() / max(1, int(bw.sum()))), 4),
            'base_right_extra_wrong': round(float((bc & ~er).sum() / max(1, int(bc.sum()))), 4),
        }

    meta = {'n_images': n, 'px': int(len(y)), 'fold_by': args.fold_by, 'null': args.null,
            'readers': args.readers, 'seeds': args.seeds, 'train_px': args.train_px,
            'wd': args.wd, 'side': int(side), 'px_stride': int(px_stride)}
    readers_out = {}
    result = {'meta': meta, 'raw': raw, 'readers': readers_out,
              'raw_argmax_miou': raw_argmax_miou, 'complement': complement}

    def write():
        json.dump(result, open(args.out, 'w'), indent=1)
        _write_md(Path(args.out).with_suffix('.md'), result)

    write()
    t0 = time.time()
    for reader in args.readers.split(','):
        if reader not in _READER_CHOICES:
            raise ValueError(f"읽기 방식: {reader}(선택지 {_READER_CHOICES})")
        ro = {'variants': {}, 'delta_raw': {}, 'delta_vs_null': {}}
        if reader == 'mlp':
            ro['delta_base'] = {}
        readers_out[reader] = ro
        variants = [('base', None)] if reader == 'mlp' else []
        for name in names:
            variants += [(name, (name, 'same')), (f'{name}@null', (name, 'null'))]
        for vn, spec in variants:
            if spec is None:
                E = None
            elif spec[1] == 'same':
                E = extra_px(spec[0], False, False)
            else:
                E = extra_px(spec[0], True, args.null == 'shuffled')
            fp = [fit_predict_reader(reader, B, y, E, fold_pix, k=args.folds, seed=s,
                                     train_px=args.train_px, wd=args.wd,
                                     steps=args.steps, batch=args.batch)
                  for s in range(args.seeds)]
            ps = [p for p, _ in fp]
            rs = [summarize(p) for p in ps]
            m = {kk: float(np.mean([r[kk] for r in rs])) for kk in ('all', 'day', 'night')}
            m['std'] = float(np.std([r['all'] for r in rs]))
            m['per_class'] = np.mean([r['per_class'] for r in rs], 0).tolist()
            m['cond8'] = {}
            for c in _CELLS:
                vals = [r['cond8'][c] for r in rs]
                m['cond8'][c] = (float(np.nanmean(vals))
                                 if any(np.isfinite(v) for v in vals) else float('nan'))
            m['boot'] = paired_boot(conf_rec(ps[0]), raw_conf_rec)
            if reader == 'wsel':
                # wsel 은 시드 무관(학습 없음)이라 시드 0 의 겹별 w 를 남긴다.
                m['w_picked'] = [float(w) for w in fp[0][1]]
            ro['variants'][vn] = m
            dr = {kk: round(m[kk] - raw[kk], 3) for kk in ('all', 'day', 'night')}
            ro['delta_raw'][vn] = dr
            wtxt = f" w={m['w_picked']}" if 'w_picked' in m else ''
            print(f"{reader:6s} {vn:22s} {m['all']:6.2f} (Δ{dr['all']:+.2f}) "
                  f"낮 Δ{dr['day']:+.2f} 밤 Δ{dr['night']:+.2f} ±{m['std']:.2f} "
                  f"부트 [{m['boot'][1]:+.2f},{m['boot'][2]:+.2f}]{wtxt}  {time.time() - t0:.0f}s",
                  flush=True)
            write()
        for name in names:
            if name in ro['delta_raw'] and f'{name}@null' in ro['delta_raw']:
                ds, dn = ro['delta_raw'][name], ro['delta_raw'][f'{name}@null']
                ro['delta_vs_null'][name] = {kk: round(ds[kk] - dn[kk], 3)
                                             for kk in ('all', 'day', 'night')}
                print(f"[DELTA_VS_NULL] {reader} {name} "
                      f"전체={ro['delta_vs_null'][name]['all']:+.2f} "
                      f"낮={ro['delta_vs_null'][name]['day']:+.2f} "
                      f"밤={ro['delta_vs_null'][name]['night']:+.2f}", flush=True)
        if reader == 'mlp' and 'base' in ro['variants']:
            bv = ro['variants']['base']
            for name in names:
                if name in ro['variants']:
                    nvv = ro['variants'][name]
                    ro['delta_base'][name] = {kk: round(nvv[kk] - bv[kk], 3)
                                              for kk in ('all', 'day', 'night')}
        write()
    print('STACK_DONE', flush=True)
    return result


def _write_md(path, out):
    meta = out['meta']
    raw = out['raw']
    lines = [f"# stack_complement — n={meta['n_images']} px={meta['px']} "
             f"fold_by={meta['fold_by']} null={meta['null']} seeds={meta['seeds']} "
             f"train_px={meta['train_px']} wd={meta['wd']} side={meta['side']} px_stride={meta['px_stride']}",
             '',
             f"raw argmax: 전체 {raw['all']:.2f} / 낮 {raw['day']:.2f} / 밤 {raw['night']:.2f}", '']
    for reader, ro in out['readers'].items():
        lines.append(f"## {reader}")
        lines.append('| 변형 | mIoU | Δ전체 | Δ낮 | Δ밤 | 부트 5%~95% | 대조를 뺀 이득(전체/낮/밤) |')
        lines.append('|---|---|---|---|---|---|---|')
        for vn, m in ro['variants'].items():
            dr = ro['delta_raw'].get(vn, {})
            boot = m.get('boot', [0, 0, 0])
            dvn = ''
            if vn in ro.get('delta_vs_null', {}):
                v = ro['delta_vs_null'][vn]
                dvn = f"{v['all']:+.2f}/{v['day']:+.2f}/{v['night']:+.2f}"
            lines.append(f"| {vn} | {m['all']:.2f}±{m['std']:.2f} | {dr.get('all', 0):+.2f} | "
                         f"{dr.get('day', 0):+.2f} | {dr.get('night', 0):+.2f} | "
                         f"[{boot[1]:+.2f},{boot[2]:+.2f}] | {dvn} |")
        lines.append('')
    lines += ['## 원본 argmax mIoU(다시 읽지 않음)', '| 모델 | mIoU |', '|---|---|']
    for k, v in out['raw_argmax_miou'].items():
        lines.append(f"| {k} | {v:.2f} |")
    lines += ['', '## 보완도(기준 대비)',
              '| 추가 모델 | 기준틀림∩추가맞음 | 기준맞음∩추가틀림 |', '|---|---|---|']
    for k, v in out['complement'].items():
        lines.append(f"| {k} | {v['base_wrong_extra_right']:.3f} | {v['base_right_extra_wrong']:.3f} |")
    path.write_text('\n'.join(lines) + '\n')


# ── 입력 경로: 모델에서 모으기 / npz 에서 읽기 ───────────────────────────────
def run_gather(args):
    device = torch.device(args.device)
    base_net, base_dcfg = _load_reliadino(args.base_cfg, args.base_ckpt, device)
    base = gather_base(base_net, base_dcfg, args, device)
    del base_net
    n = base['n']
    files = base['files']

    nv = [len(v) for v in base['y']]
    y_all = torch.cat(base['y'])
    base_feat = torch.cat([b.float() for b in base['base_valid']])
    valid_pos = torch.cat(base['valid_pos'])

    # 겹·대조는 보정에서 recompute 하지만, 참고용으로 기본 설정의 값을 dump 에 함께 남긴다.
    folds0 = make_folds(files, k=args.folds, seed=0, by=args.fold_by)
    partner0 = null_partner(files, seed=0,
                            mode='same_cell' if args.null == 'same_cell' else 'other_rec')

    dumpd = None
    if args.dump:
        dumpd = {'base': base_feat.half().numpy(), 'y': y_all.numpy().astype(np.uint8),
                 'nv': np.asarray(nv, np.int64),
                 'valid_pos': valid_pos.numpy().astype(np.int32),
                 'files': np.asarray([str(f) for f in files]),
                 'fold': np.asarray(folds0, np.int16),
                 'cell': np.asarray(base['cell']),
                 'partner': np.asarray(partner0, np.int32),
                 'side': np.int32(args.side), 'px_stride': np.int32(args.px_stride)}

    full = {}
    for prov in [parse_extra(e) for e in args.extra]:
        name = prov['name']
        print(f"[GATHER] 추가 모델 {name}", flush=True)
        fl = gather_extra(prov, args.root, args.side, args.px_stride,
                          n, device, files, base['label_head3'])
        full[name] = torch.stack(fl).numpy()                      # (n, G, 19)
        if dumpd is not None:
            dumpd['full_' + name] = full[name]
            np.savez(args.dump, **dumpd)
            print(f"[DUMP] {name} → {args.dump}", flush=True)
        del fl

    if dumpd is not None:
        np.savez(args.dump, **dumpd)
        print(f"[DUMP] 저장 완료 → {args.dump}", flush=True)

    if args.gather_only:
        print('GATHER_ONLY_DONE', flush=True)
        return
    read_calibrate(base=base_feat.half().numpy(), y=y_all.numpy().astype(np.uint8),
                   nv=nv, valid_pos=valid_pos.numpy().astype(np.int32),
                   files=files, cell=base['cell'], full={k: v for k, v in full.items()},
                   side=args.side, px_stride=args.px_stride, args=args)


def run_from_dump(args):
    d = np.load(args.from_dump, allow_pickle=False)
    files = [str(f) for f in d['files']]
    cell = [str(c) for c in d['cell']]
    side = int(d['side']) if 'side' in d.files else args.side
    px_stride = int(d['px_stride']) if 'px_stride' in d.files else args.px_stride
    all_names = [k[5:] for k in d.files if k.startswith('full_')]
    if args.extra:
        want = {e.split('=')[0] for e in args.extra}
        names = [nm for nm in all_names if nm in want]
        missing = want - set(names)
        if missing:
            raise ValueError(f"--from-dump 에 없는 추가 모델: {sorted(missing)} "
                             f"(있는 것: {all_names})")
    else:
        names = all_names
    full = {nm: d['full_' + nm] for nm in names}
    read_calibrate(base=d['base'], y=d['y'], nv=d['nv'], valid_pos=d['valid_pos'],
                   files=files, cell=cell, full=full, side=side, px_stride=px_stride, args=args)


def main():
    args = parse_args()
    if args.from_dump:
        run_from_dump(args)
        return
    missing = [flag for flag, val in (('--base-cfg', args.base_cfg),
                                      ('--base-ckpt', args.base_ckpt),
                                      ('--root', args.root)) if not val]
    if missing:
        raise SystemExit(f"모델에서 자료를 모으려면 {missing} 가 필요하다(또는 --from-dump 를 써라).")
    run_gather(args)


if __name__ == '__main__':
    main()
