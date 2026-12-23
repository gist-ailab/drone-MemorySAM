#!/usr/bin/env python3
"""tools/diag_muses_rect_eval.py — MUSES val을 정사각(letterbox)·직사각(채움 제거)
두 방식으로 한 번에 평가하는 진단 스크립트.

Why: 공식 도구(tools/eval_muses_official.py)는 1080x1920 영상을 위아래 420 화소씩
채운 정사각 입력으로 평가한다 — 입력의 44% 가 채움이다. 채움 없이 학습한 모델에서
이 채움이 점수를 깎는지 보려고 같은 체크포인트를 두 방식으로 비교한다.

- square: 공식 도구와 똑같은 입력과 채점. 채움이 있는 정사각 입력을 넣고, logits 에서 채움을 잘라 낸 뒤
  1080x1920 으로 올려 원본 정답으로 채점한다. 값이 공식 도구의 official 값과 같아야 한다.
- rect  : 같은 정사각 입력에서 채움 띠를 먼저 잘라 낸 직사각 입력(내용 화소 값은 비트 단위로 같다)을 모델에
  넣는다. 채점은 square 와 같다. 따라서 두 값의 차이는 모델이 채움을 보는지 여부 하나다.

실행 예시:
  PYTHONPATH=semseg/models/sam2:. python tools/diag_muses_rect_eval.py \
    --cfg configs/eval/muses_rgbelr_P39_1_s2_768.yaml \
    --ckpt /drone_nas/.../best_checkpoint.pth \
    --gpu 0 --out ~/rect_eval --sides 1024,1536,1792 --modes square,rect
"""
import argparse
import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# torch 보다 먼저 공식 도구를 import 한다 — 공식 도구 상단의 --gpu 조기 처리
# (sys.argv 스캔 → CUDA_VISIBLE_DEVICES 설정)가 이 스크립트의 --gpu 에도 적용된다.
from tools.eval_muses_official import (                                  # noqa: E402
    iou_from_hist, letterbox_valid_box, sanity_check_geometry,
)

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402
import torch.nn.functional as F                                          # noqa: E402
import yaml                                                              # noqa: E402
from torch.utils.data import DataLoader, Subset                          # noqa: E402
from tqdm import tqdm                                                    # noqa: E402

from semseg.augmentations_mm import get_val_augmentation                 # noqa: E402
from semseg.datasets.muses import MUSES                                  # noqa: E402
from semseg.models.reliadino.model import build_reliadino                # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True, help='training config (protocol source of truth)')
    ap.add_argument('--ckpt', required=True, help='*_checkpoint.pth or a raw state_dict')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--dataset-root', default=None, help='override DATASET.ROOT only')
    ap.add_argument('--out', required=True, help='output dir (summary.csv / per_class.csv / report.json)')
    ap.add_argument('--sides', default='1024,1536,1792', help='comma-separated square sides')
    ap.add_argument('--modes', default='square,rect', help='comma-separated subset of square,rect')
    ap.add_argument('--limit', type=int, default=None, help='stop after N images per side')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--conditions', default=None,
                    help="evaluate only these weather/tod conditions, e.g. 'fog/night,rain/day'")
    return ap.parse_args()


def build_model(cfg, ckpt_path, n_classes, device):
    """공식 도구와 같은 생성·가중치 로드(strict=False 로 읽고 누락·추가 키 모두 비었는지 assert)."""
    model = build_reliadino(cfg, n_classes)
    # weights_only=False: our ckpts carry optimizer/scaler state (torch>=2.6 default flip)
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ck.get('model_state_dict', ck)
    msg = model.load_state_dict(state, strict=False)
    assert not msg.missing_keys and not msg.unexpected_keys, \
        f"state_dict mismatch: missing={msg.missing_keys[:3]} unexpected={msg.unexpected_keys[:3]}"
    print(f"[ckpt] {Path(ckpt_path).name} epoch={ck.get('epoch', '?')} loaded clean", flush=True)
    return model.to(device).eval(), ck.get('epoch', None)


def make_loader(dcfg, side, workers, conditions):
    """공식 도구와 같은 val 데이터셋+로더. --conditions 면 영상 경로 조건으로 Subset."""
    transform = get_val_augmentation([side, side], dataset_cfg=dcfg)
    ds = MUSES(dcfg['ROOT'], 'val', transform, dcfg['MODALS'], return_meta=True,
               proj_dir=dcfg.get('PROJ_DIR', 'projected_to_rgb'))
    if conditions:
        wanted = set(conditions)
        have = {'/'.join(Path(f).parts[-3:-1]) for f in ds.files}
        missing = wanted - have
        if missing:
            print(f"[warn] val 에 없는 조건(무시): {sorted(missing)}", flush=True)
        idx = [i for i, f in enumerate(ds.files)
               if '/'.join(Path(f).parts[-3:-1]) in wanted]
        if not idx:
            raise SystemExit(f"--conditions {sorted(wanted)} 에 해당하는 영상이 없다")
        print(f"[conditions] {sorted(wanted & have)} -> {len(idx)} images", flush=True)
        ds = Subset(ds, idx)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, pin_memory=True)


def run_side(model, loader, side, modes, device, n_classes, limit):
    """한 side 의 loader 를 한 번만 돌면서 square·rect 두 방식을 같은 배치로 채점한다."""
    t0, t1, l0, l1 = letterbox_valid_box(1080, 1920, side)
    if (t1 - t0) % 16 or (l1 - l0) % 16:
        raise SystemExit("side 는 256 의 배수를 쓴다(1024 → 576×1024, 1536 → 864×1536, 1792 → 1008×1792)")

    hists = {m: torch.zeros(n_classes, n_classes, dtype=torch.double, device=device)
             for m in modes}
    hist_cond = {m: OrderedDict() for m in modes}
    n_cond = {m: OrderedDict() for m in modes}

    def accum(h, gt, pred):                                   # 공식 도구 accum 과 같은 식
        keep = (gt != 255) & (gt < n_classes) & (pred < n_classes)
        if keep.sum() == 0:
            return
        flat = gt[keep].long() * n_classes + pred[keep].long()
        h += torch.bincount(flat, minlength=n_classes ** 2)[:n_classes ** 2] \
            .view(n_classes, n_classes).double()

    def accum_cond(mode, cond, gt, pred):
        if cond not in hist_cond[mode]:
            hist_cond[mode][cond] = torch.zeros(n_classes, n_classes, dtype=torch.double,
                                                device=device)
            n_cond[mode][cond] = 0
        accum(hist_cond[mode][cond], gt, pred)
        n_cond[mode][cond] += 1

    n_done = 0
    with torch.no_grad():
        for images, _label, meta in tqdm(loader, desc=f'eval side={side}'):
            images = [x.to(device, non_blocking=True) for x in images]
            cond = '/'.join(Path(meta['paths']['img'][0]).parts[-3:-1])   # weather/tod

            H, W = int(meta['orig_h'][0]), int(meta['orig_w'][0])
            gt_full = meta['orig_label'][0].to(device)
            for m in modes:
                if m == 'square':                             # 공식 도구와 같다: 채움이 있는 입력, logits 에서 채움 제거
                    logits, _ = model(images, True)
                    logits = logits[:, :, t0:t1, l0:l1]
                else:                                         # 입력에서 채움 띠 제거(내용 화소 값은 그대로)
                    logits, _ = model([x[..., t0:t1, l0:l1] for x in images], True)
                assert logits.shape[-2:] == (t1 - t0, l1 - l0), f"logits {tuple(logits.shape)}"
                up = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)
                pred_full = up.argmax(1).squeeze(0)
                assert gt_full.shape == pred_full.shape, f"{gt_full.shape} vs {pred_full.shape}"
                accum(hists[m], gt_full, pred_full)
                accum_cond(m, cond, gt_full, pred_full)

            n_done += 1
            if limit and n_done >= limit:
                break

    results = []
    for m in modes:
        iou, miou_present, _, _ = iou_from_hist(hists[m])
        cond_res = {}
        for c, h in hist_cond[m].items():
            _, mc_present, _, _ = iou_from_hist(h)
            cond_res[c] = round(mc_present, 4)
        r = {
            'side': side,
            'mode': m,
            'input_hw': f'{side}x{side}' if m == 'square' else f'{t1 - t0}x{l1 - l0}',
            'n_images': n_done,
            'mIoU_present': round(miou_present, 4),
            'per_class': [None if np.isnan(v) else round(float(v), 4) for v in iou],
            'per_condition': cond_res,
        }
        results.append(r)
        print(f"[RECT] side={side} mode={m} input={r['input_hw']} mIoU={miou_present:.2f}",
              flush=True)
    return results


def write_outputs(outdir, results, info, class_names):
    """side 가 끝날 때마다 다시 써서, 중간에 끊겨도 앞의 결과가 남게 한다."""
    conds = sorted({c for r in results for c in r['per_condition']})
    with open(outdir / 'summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['side', 'mode', 'input_hw', 'mIoU'] + conds)
        for r in results:
            w.writerow([r['side'], r['mode'], r['input_hw'], r['mIoU_present']]
                       + [r['per_condition'].get(c, '') for c in conds])
    with open(outdir / 'per_class.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['side', 'mode'] + list(class_names))
        for r in results:
            w.writerow([r['side'], r['mode']]
                       + [('' if v is None else v) for v in r['per_class']])
    report = dict(info)
    report['results'] = {f"{r['side']}/{r['mode']}": r for r in results}
    with open(outdir / 'report.json', 'w') as f:
        json.dump(report, f, indent=2)


def main():
    args = parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(open(args.cfg))
    dcfg = cfg['DATASET']
    if str(dcfg.get('NAME', '')).strip().upper() != 'MUSES':
        raise SystemExit(f"--cfg must be a MUSES config (DATASET.NAME={dcfg.get('NAME')!r}); "
                         "this tool's letterbox geometry is MUSES-specific.")
    if args.dataset_root:
        dcfg['ROOT'] = args.dataset_root
    device = (torch.device('cpu') if not torch.cuda.is_available()
              else torch.device(cfg.get('DEVICE', 'cuda')))

    sides = [int(x) for x in args.sides.split(',')]
    modes = [m.strip() for m in args.modes.split(',')]
    for m in modes:
        if m not in ('square', 'rect'):
            raise SystemExit(f"--modes 원소는 square|rect 여야 한다 (got {m!r})")
    conditions = ([c.strip() for c in args.conditions.split(',')]
                  if args.conditions else None)

    n_classes, class_names = len(MUSES.CLASSES), list(MUSES.CLASSES)
    model, epoch = build_model(cfg, args.ckpt, n_classes, device)   # 모델은 한 번만

    results = []
    for side in sides:
        geo = sanity_check_geometry(side=side)
        print(f"[sanity] letterbox inverse verified @side={side}: {geo}", flush=True)
        loader = make_loader(dcfg, side, args.workers, conditions)
        results.extend(run_side(model, loader, side, modes, device, n_classes, args.limit))
        write_outputs(outdir, results, {
            'ckpt': str(args.ckpt),
            'epoch': epoch,
            'n_images': results[-1]['n_images'] if results else 0,
            'args': vars(args),
        }, class_names)
        print(f"[saved] {outdir}/summary.csv (+per_class.csv, report.json) @side={side}",
              flush=True)


if __name__ == '__main__':
    main()
