#!/usr/bin/env python
"""
tools/smoke_project_muses_lidar.py — LiDAR paramset smoke check (read-only, memory-only).

Verifies, without writing any file (the MUSES root is only read):
  S1 regression: 'ours' lidar render == projected_to_rgb/lidar/*.png and 'dgfusion'
     lidar render == projected_to_rgb_dgf/lidar/*.png, byte-wise (np.array_equal),
     on val frames + one train frame.
  S2 'mc2' == the historical (2,2) max-dilation applied to the motion-compensated
     point map (independent devkit re-computation), and != 'ours' (mc=False).
  S3 'mc7near' valid pixels (range > 0) sit exactly where 'dgfusion' ((7,7) dilate)
     has valid pixels.
  S4 'mc7near' range == min original-point range within the 7x7 window, within the
     1/150 encoding resolution; window ties use the closer point.
  S5 every valid 'mc7near' pixel carries the (range, intensity, height) triple of a
     single original point (the independent nearest-point winner).
  S6 encoded output: dtype uint16, shape (1080, 1920, 3), empty pixels == 15000.

The renders go through project_muses_dgfusion.render_lidar(), i.e. the exact
computation project_one runs before saving.

Run:
  /home/jemo/anaconda3/envs/MMSS_SAM/bin/python tools/smoke_project_muses_lidar.py
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/
import project_muses_dgfusion as dgft

FAILURES = []


def report(name, ok, detail):
    print(('[PASS] ' if ok else '[FAIL] ') + f'{name} {detail}', flush=True)
    if not ok:
        FAILURES.append(name)


def ref_nearest_map(uv, points, k, w, h):
    """Independent nearest-point reference (no lexsort, offset-by-offset update).

    Same contract as dgft.splat_nearest: pixel s paints rows/cols
    s + k//2 - (k-1) .. s + k//2; smallest range wins; ties -> smaller point index.
    Same-source-pixel collisions are resolved first (closest point wins, per the
    "원본 점 지도에서 같은 화소에 두 점이 겹치면 가까운 쪽" rule): numpy fancy
    assignment keeps the LAST duplicate, so assigning in (range desc, index desc)
    order leaves the closest point per pixel.
    Returns (best_rng (h, w) float64 with inf for empty, best_idx (h, w) int64
    with -1 for empty).
    """
    u = uv[0].astype(int)
    v = uv[1].astype(int)
    rng = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2 + points[:, 2] ** 2)
    n = u.size
    o = np.argsort(rng, kind='stable')[::-1]      # range desc; ties: index desc
    surv = np.full(h * w, -1, dtype=np.int64)
    surv[v[o] * w + u[o]] = np.arange(n, dtype=np.int64)[o]
    sidx = surv[surv >= 0]                        # surviving point per source pixel
    sflat = np.nonzero(surv >= 0)[0]
    sv = sflat // w
    su = sflat % w
    srng = rng[sidx]

    best_rng = np.full(h * w, np.inf)
    best_idx = np.full(h * w, -1, dtype=np.int64)
    for dvr in range(k // 2 - (k - 1), k // 2 + 1):
        for dur in range(k // 2 - (k - 1), k // 2 + 1):
            rr = sv + dvr
            cc = su + dur
            m = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            flat = rr[m] * w + cc[m]
            pi = sidx[m]
            r = srng[m]
            cur_idx = best_idx[flat]
            take = ((cur_idx < 0) | (r < best_rng[flat])
                    | ((r == best_rng[flat]) & (pi < cur_idx)))
            fs = flat[take]
            best_rng[fs] = r[take]
            best_idx[fs] = pi[take]
    return best_rng.reshape(h, w), best_idx.reshape(h, w)


def encode(img):
    return dgft._M['rescale'](img, 150, 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--muses_root', default='/mnt/SSD2/dset/MUSES')
    ap.add_argument('--frames', type=int, default=4,
                    help='total frames: (N-1) val + 1 train, meta.json order')
    a = ap.parse_args()

    t0 = time.time()
    dgft._init('official', a.muses_root)
    from processing.utils import load_meta_data
    meta = load_meta_data(a.muses_root)
    n_train = min(1, a.frames)
    frames = ([e for e in meta.values() if e['split'] == 'val'][:a.frames - n_train]
              + [e for e in meta.values() if e['split'] == 'train'][:n_train])
    print(f'muses_root={a.muses_root} frames={len(frames)} '
          + ' '.join(f"[{e['split']}]{'.'.join(e['path_to_lidar'].split('/')[-1].split('.')[:-1])}"
                     for e in frames), flush=True)

    PS = dgft.PARAMSETS
    s1_ok = s2_eq_ok = s3_ok = s4_ok = s5_ok = s6_ok = True
    s2_ne_ok = False   # one differing frame is enough (motion can be ~0 in a frame)
    s1_det, s2_det, s3_det, s4_det, s5_det = [], [], [], [], []
    splat_secs = []

    for e in frames:
        rel_png = e['path_to_lidar'].replace('.bin', '.png')
        tag = '.'.join(rel_png.split('/')[-1].split('.')[:-1])

        img_ours = dgft.render_lidar(a.muses_root, e, PS['ours']['lidar'])
        png_ours = encode(img_ours)
        img_dgf = dgft.render_lidar(a.muses_root, e, PS['dgfusion']['lidar'])
        png_dgf = encode(img_dgf)
        png_mc2 = encode(dgft.render_lidar(a.muses_root, e, PS['mc2']['lidar']))
        ts = time.time()
        img_near = dgft.render_lidar(a.muses_root, e, PS['mc7near']['lidar'])
        splat_secs.append(time.time() - ts)
        png_near = encode(img_near)

        # --- S1: byte-wise regression against the baked baselines
        base = cv2.imread(os.path.join(a.muses_root, 'projected_to_rgb', rel_png),
                          cv2.IMREAD_UNCHANGED)
        base_dgf = cv2.imread(os.path.join(a.muses_root, 'projected_to_rgb_dgf', rel_png),
                              cv2.IMREAD_UNCHANGED)
        ok_ours = base is not None and np.array_equal(png_ours, base)
        ok_dgf = base_dgf is not None and np.array_equal(png_dgf, base_dgf)
        s1_ok &= ok_ours and ok_dgf
        s1_det.append(f'{tag}:ours={ok_ours},dgf={ok_dgf}')

        # --- S2: mc2 == independent (2,2) max-dilate of the mc=True point map
        img_ref = dgft._M['lidar'](os.path.join(a.muses_root, e['path_to_lidar']),
                                   dgft._M['calib'], e, True, a.muses_root,
                                   dgft.TARGET_SHAPE, enlarge_lidar_points=False)
        m = img_ref[:, :, 2] != 0.
        img_ref[m, 2] += dgft._HEIGHT_OFFSET
        img_ref = dgft._M['dilate'](img_ref, kernel_shape=(2, 2))
        img_ref[img_ref[:, :, 2] != 0., 2] -= dgft._HEIGHT_OFFSET
        eq_ref = np.array_equal(png_mc2, encode(img_ref))
        ne_ours = not np.array_equal(png_mc2, png_ours)
        s2_eq_ok &= eq_ref
        s2_ne_ok |= ne_ours
        s2_det.append(f'{tag}:eq_ref={eq_ref},ne_ours={ne_ours}')

        # --- S3: valid-pixel footprint == dgfusion's
        mask_near = img_near[:, :, 0] > 0
        mask_dgf = img_dgf[:, :, 0] > 0
        eq_mask = bool(np.array_equal(mask_near, mask_dgf))
        s3_ok &= eq_mask
        s3_det.append(f'{tag}:near={int(mask_near.sum())},dgf={int(mask_dgf.sum())},'
                      f'eq={eq_mask}')

        # --- S4/S5 reference: independent nearest-point winner map
        uv, pts = dgft._M['points'](os.path.join(a.muses_root, e['path_to_lidar']),
                                    dgft._M['calib'], e, True, a.muses_root,
                                    dgft.TARGET_SHAPE)
        best_rng, best_idx = ref_nearest_map(uv, pts, 7, dgft.TARGET_SHAPE[0],
                                             dgft.TARGET_SHAPE[1])
        valid = mask_near
        eq_valid = bool(np.array_equal(valid, np.isfinite(best_rng)))
        dec = png_near[:, :, 0].astype(np.float64) / 150.0 - 100.0
        max_err = float(np.abs(dec - best_rng)[valid].max()) if valid.any() else 0.0
        # 1/150 = one encoding quantum; +1e-4 covers the float32 value representation
        ok4 = eq_valid and max_err <= 1.0 / 150.0 + 1e-4
        s4_ok &= ok4
        s4_det.append(f'{tag}:valid={int(valid.sum())},win_eq={eq_valid},'
                      f'max_err={max_err:.2e}')

        pi = best_idx[valid]
        vals = np.stack([np.sqrt(pts[pi, 0] ** 2 + pts[pi, 1] ** 2 + pts[pi, 2] ** 2),
                         pts[pi, 3], pts[pi, 2]], axis=1).astype(np.float32)
        exp = np.clip((vals + 100) * 150, 0, 65535).astype(np.uint16)
        mism = int((exp != png_near[valid]).any(axis=1).sum())
        s5_ok &= mism == 0
        s5_det.append(f'{tag}:mismatch={mism}/{int(valid.sum())}')

        # --- S6: encoding contract
        s6_ok &= (png_near.dtype == np.uint16
                  and png_near.shape == (1080, 1920, 3)
                  and bool((png_near[~valid] == 15000).all()))

    report('S1 ours+dgfusion == baseline PNGs (val3+train1, np.array_equal)',
           s1_ok, '; '.join(s1_det))
    report('S2 mc2 == (2,2) max on mc=True points', s2_eq_ok, '; '.join(s2_det))
    report('S2 mc2 != ours (motion compensation matters)', s2_ne_ok, '; '.join(s2_det))
    report('S3 mc7near valid mask == dgfusion valid mask', s3_ok, '; '.join(s3_det))
    report('S4 mc7near range == 7x7 window min (<=1/150+1e-4)', s4_ok, '; '.join(s4_det))
    report('S5 mc7near triples from one point each', s5_ok, '; '.join(s5_det))
    report('S6 uint16 (1080,1920,3), empty==15000', s6_ok,
           f'max_splat={(max(splat_secs) if splat_secs else 0):.3f}s/frame')
    print(f'elapsed={time.time() - t0:.1f}s failures={len(FAILURES)}')
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
