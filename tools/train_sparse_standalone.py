"""[DRN-261225-01] 희소 센서 전용 인코더 단독 학습·평가.

주 백본을 쓰지 않고 희소 인코더(+가벼운 머리)만 직접 감독으로 학습한다. 쓰는
가중치는 **마지막 epoch** 이다(val 로 고르지 않는다 — val 을 M1~M6 측정에 쓰기 때문).

실행:
  PYTHONPATH=semseg/models/sam2:. python tools/train_sparse_standalone.py \
      --cfg configs/amphibious-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSR_s2_768.yaml \
      --arm A --out <폴더>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from semseg.augmentations_mm import get_train_augmentation, get_val_augmentation
from semseg.datasets.muses import MUSES
from semseg.models.reliadino.fusion import ce_ignore255
from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
from semseg.utils.utils import fix_seeds
from tools.sparse_standalone_common import cond_of, miou_from_conf, add_conf, NC_DEFAULT

NC = NC_DEFAULT


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--arm', required=True, choices=StandaloneSparseSeg.ARMS)
    ap.add_argument('--seed', type=int, default=20260902)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup-epochs', type=float, default=1.0)
    ap.add_argument('--clip', type=float, default=5.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--dataset-root', default=None)
    ap.add_argument('--modal', default='lidar')
    ap.add_argument('--eval-side', type=int, default=1024)
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--limit-val', type=int, default=0)
    return ap.parse_args()


def build_datasets(cfg, args):
    """train_reliadino.py 395~424 행과 같은 방식으로 MUSES 데이터셋을 만든다."""
    dataset_cfg = copy.deepcopy(cfg['DATASET'])
    if args.dataset_root:
        dataset_cfg['ROOT'] = args.dataset_root
    if str(dataset_cfg.get('NAME', '')).upper() != 'MUSES':
        raise ValueError(f"MUSES 전용 도구다 (DATASET.NAME={dataset_cfg.get('NAME')!r}).")
    if list(dataset_cfg.get('MODALS', [])) != [args.modal]:
        raise ValueError(f"config MODALS={dataset_cfg.get('MODALS')} 가 --modal [{args.modal}] 과 다르다.")
    if (dataset_cfg.get('PHYSAUG') or {}).get('ENABLE', False):
        raise ValueError("PHYSAUG.ENABLE 이 켜져 있다 — 단독 학습은 물리 증강을 쓰지 않는다.")
    ignore = dataset_cfg.get('IGNORE_LABEL', 255)
    proj_dir = dataset_cfg.get('PROJ_DIR', 'projected_to_rgb')
    tr_tf = get_train_augmentation(cfg['TRAIN']['IMAGE_SIZE'], seg_fill=ignore, dataset_cfg=dataset_cfg)
    va_tf = get_val_augmentation([args.eval_side, args.eval_side], dataset_cfg=dataset_cfg)
    root = dataset_cfg['ROOT']
    trainset = MUSES(root, 'train', tr_tf, dataset_cfg['MODALS'], proj_dir=proj_dir)
    valset = MUSES(root, 'val', va_tf, dataset_cfg['MODALS'], proj_dir=proj_dir)
    return dataset_cfg, trainset, valset


def lr_at(step, total, warmup, base_lr):
    """step 단위 선형 warmup 뒤 cosine(0 까지)."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def evaluate(model, loader, files, device, nc=NC):
    """val 전체. 라벨 크기로 키운 logits 의 argmax 로 혼동 행렬·mIoU·낮/밤 mIoU."""
    model.eval()
    conf = np.zeros((nc, nc), np.int64)
    conf_day = np.zeros((nc, nc), np.int64)
    conf_night = np.zeros((nc, nc), np.int64)
    for i, (imgs, lbl) in enumerate(loader):
        x = imgs[0].to(device).float()
        g = lbl[0].to(device).long()
        logits = model(x)['logits']
        if logits.shape[-2:] != g.shape:
            logits = F.interpolate(logits.float(), size=g.shape, mode='bilinear', align_corners=False)
        p = logits[0].argmax(0)
        v = g != 255
        add_conf(conf, g[v], p[v], nc)
        tod = cond_of(files[i])[1]
        add_conf(conf_night if tod == 'night' else conf_day, g[v], p[v], nc)
    miou = miou_from_conf(conf, nc)
    per_class = [float(conf[j, j] / max(1, conf[j].sum() + conf[:, j].sum() - conf[j, j]))
                 for j in range(nc)]
    day = miou_from_conf(conf_day, nc)
    night = miou_from_conf(conf_night, nc)
    return miou, day, night, per_class


def main():
    args = parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(4)
    device = torch.device(args.device)
    cfg = yaml.safe_load(open(args.cfg))
    fix_seeds(args.seed)

    dataset_cfg, trainset, valset = build_datasets(cfg, args)
    tr_idx = list(range(len(trainset)))[:args.limit_train] if args.limit_train else list(range(len(trainset)))
    va_idx = list(range(len(valset)))[:args.limit_val] if args.limit_val else list(range(len(valset)))
    val_files = [valset.files[j] for j in va_idx]
    trainsub = Subset(trainset, tr_idx)
    valsub = Subset(valset, va_idx)

    gen = torch.Generator()
    gen.manual_seed(args.seed)

    def worker_init(wid):
        import random as _r
        s = args.seed + wid
        _r.seed(s)
        np.random.seed(s % (2 ** 32))

    nw = args.workers
    tr_kw = dict(num_workers=nw, pin_memory=(args.device == 'cuda'),
                 worker_init_fn=worker_init, generator=gen)
    if nw > 0:
        tr_kw.update(persistent_workers=True)
    trainloader = DataLoader(trainsub, batch_size=args.batch, shuffle=True,
                             drop_last=True, **tr_kw)
    va_kw = dict(num_workers=min(nw, 4), pin_memory=(args.device == 'cuda'))
    valloader = DataLoader(valsub, batch_size=1, shuffle=False, **va_kw)

    model = StandaloneSparseSeg(args.arm, num_classes=NC).to(device)
    pc = model.param_counts()
    print(f"[STANDALONE] arm={args.arm} params total={pc['total']} trainable={pc['trainable']} "
          f"encoder={pc['encoder']} head={pc['head']}", flush=True)
    print(f"[DATA] train={len(trainsub)} val={len(valsub)} modal={args.modal} "
          f"resample={dataset_cfg.get('SPARSE_RESAMPLE', 'none')}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    updates_per_epoch = max(1, len(trainloader) // args.accum)
    total_updates = args.epochs * updates_per_epoch
    warmup_updates = int(round(args.warmup_epochs * updates_per_epoch))

    use_amp = (args.device == 'cuda') and (not args.no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    evals = []
    step = 0
    last_eval = None       # 마지막으로 수행한 평가 (epoch, miou, day, night, per_class)

    def dump_metrics(final):
        metrics = {'arm': args.arm, 'seed': args.seed, 'params': pc, 'evals': evals,
                   'final': final, 'pretrained_ok': True if args.arm == 'C' else None}
        json.dump(metrics, open(out / 'metrics.json', 'w'), indent=1)

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        loss_sum, loss_n = 0.0, 0
        optim.zero_grad(set_to_none=True)
        for it, (imgs, lbl) in enumerate(trainloader):
            x = imgs[0].to(device).float()
            g = lbl.to(device).long()
            cm = torch.cuda.amp.autocast(enabled=use_amp) if use_amp else _nullctx()
            with cm:
                logits = model(x)['logits']
                logits_up = F.interpolate(logits.float(), size=g.shape[-2:],
                                          mode='bilinear', align_corners=False)
                loss = ce_ignore255(logits_up, g) / args.accum
            scaler.scale(loss).backward()
            loss_sum += float(loss) * args.accum
            loss_n += 1
            if (it + 1) % args.accum == 0:
                for grp in optim.param_groups:
                    grp['lr'] = lr_at(step, total_updates, warmup_updates, args.lr)
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(params, args.clip)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                step += 1
        # epoch 끝의 남은 기울기는 버린다.
        optim.zero_grad(set_to_none=True)
        print(f"[EP {epoch}] loss={loss_sum / max(1, loss_n):.4f} time={time.time() - t0:.1f}s", flush=True)

        is_last = (epoch == args.epochs - 1)
        if is_last or (args.eval_every > 0 and (epoch + 1) % args.eval_every == 0):
            miou, day, night, per_class = evaluate(model, valloader, val_files, device)
            evals.append({'epoch': epoch, 'miou': round(miou, 4),
                          'day': round(day, 4), 'night': round(night, 4)})
            last_eval = (epoch, miou, day, night, per_class)
            print(f"[EVAL ep{epoch}] miou={miou:.2f} day={day:.2f} night={night:.2f}", flush=True)
            # 중간에 끊겨도 기록이 남게 평가 때마다 덮어쓴다(final 은 마지막에만).
            dump_metrics(None)

    # 보고값 = 마지막 epoch 평가. is_last 평가가 이미 돌았으므로 재평가하지 않는다.
    if last_eval is None or last_eval[0] != args.epochs - 1:
        ep = args.epochs - 1
        miou, day, night, per_class = evaluate(model, valloader, val_files, device)
    else:
        ep, miou, day, night, per_class = last_eval
    final = {'epoch': ep, 'miou': round(miou, 4), 'day': round(day, 4),
             'night': round(night, 4), 'per_class': [round(c, 6) for c in per_class]}

    ckpt = {'state_dict': model.state_dict(), 'arm': args.arm, 'seed': args.seed,
            'epoch': args.epochs - 1, 'args': vars(args), 'dataset_cfg': dataset_cfg,
            'num_classes': NC}
    torch.save(ckpt, out / 'last.pth')
    dump_metrics(final)
    print(f"[FINAL] miou={miou:.2f} day={day:.2f} night={night:.2f} saved={out}", flush=True)
    print('TRAIN_DONE', flush=True)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == '__main__':
    main()
