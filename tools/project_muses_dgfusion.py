#!/usr/bin/env python
"""
tools/project_muses_dgfusion.py — MUSES 센서(lidar/event_camera/radar)를 DGFusion
파라미터로 RGB 평면에 재투영해 **새 폴더**에 굽는다 (기존 projected_to_rgb/ 불변).

Re-project MUSES sensors (lidar / event_camera / radar) to the RGB plane using the
*DGFusion* parameter set, into a NEW output folder (never touching the existing
`projected_to_rgb/`, which is the historical baseline that produced test 78.979).

WHY THIS SCRIPT EXISTS
----------------------
DGFusion (github.com/timbroed/DGFusion) does NOT precompute projections: its config sets
`LOAD_PROJECTED=False` for every modality and `muses_loader.load_modality_from_raw()`
calls the vendored MUSES-SDK `load_*_projection(..., enlarge_*_points=False)` per sample
and then applies dilation *itself* with the kernel from the config.

We keep our precomputed-PNG pipeline, so we bake the same operations into the PNG.
This is equivalent because DGFusion's projection+dilation both happen at full
(1920, 1080) resolution before any augmentation/resize.

DGFusion params (configs/muses/swin/dgfusion_swin_tiny_bs8_180k_muses_clre.yaml):
    LIDAR:        LOAD=True, MOTION_COMPENSATION=True,  DILATION.KERNAL=(7,7)
    EVENT_CAMERA: LOAD=True,                            DILATION.KERNAL=(3,3)
    RADAR:        LOAD=True, MOTION_COMPENSATION=True,  DILATION.KERNAL=(9,9)

LiDAR-only parameter sets:
    mc2     : MOTION_COMPENSATION=True, kernel (2,2) — same max-dilation as 'ours',
              but applied to motion-compensated points.
    mc7near : MOTION_COMPENSATION=True, kernel (7,7), mode='near' — nearest-point
              splat (splat_nearest) instead of cv2.dilate.
'near' is needed because per-channel max dilation lets a far point's range win a
pixel and mixes the three channels from different points; 'near' keeps the closest
point and takes all three channels from that single point.

We call the devkit projection functions with enlarge=False and dilate here, exactly
mirroring DGFusion. No devkit source is patched.

TWO ENGINES (why)
-----------------
* 'official' = third_party/MUSES/MUSES  (upstream timbroed/MUSES devkit)
  Used for lidar+radar. VERIFIED to reproduce the existing baseline PNGs bit-exactly.
* 'ours'     = third_party/MUSES        (repo's fixed copy)
  Used for event_camera ONLY, because the upstream event path is BROKEN here:
  each MUSES event .h5 holds exactly the last 30 ms (t is uint32 spanning 0..29999 us,
  `ms_to_idx` has 30 entries), and upstream `accumulate_events(path, 30000)` computes
  `min_t = np.amax(t) - 30000` on uint32 -> UNDERFLOWS to 4294967295 -> selects ZERO
  events. The intended semantics ("last 30 ms") == the whole file, so we use the fixed
  implementation with accumulate_us=0 (= whole file = intended 30 ms window). This
  matches DGFusion's intent and also reproduces the existing baseline.

Both engines expose a `processing` package, so they collide on sys.path; hence exactly
one engine per invocation (lidar/radar together, event_camera separately).

Output encoding matches the devkit / existing data:
    lidar, radar : uint16 PNG, value = (raw + 100) * 150   (background raw 0 -> 15000)
    event        : uint8  PNG, ch0 = +polarity count, ch1 = -polarity count, ch2 = 0

Example (two invocations — one engine per run, see TWO ENGINES above):
  python tools/project_muses_dgfusion.py --muses_root /ailab_mat2/dataset/MUSES \
    --output_folder projected_to_rgb_dgf --paramset dgfusion --modalities lidar,radar --workers 24
  python tools/project_muses_dgfusion.py --muses_root /ailab_mat2/dataset/MUSES \
    --output_folder projected_to_rgb_dgf --paramset dgfusion --modalities event_camera --workers 24
"""
import argparse
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

# Pin BLAS/OpenMP to 1 thread BEFORE numpy/cv2 import. We parallelise with processes;
# letting each worker also spawn a thread pool oversubscribes the box (measured: 48
# workers -> runnable queue ~400 on a 96-core host) and starves co-tenant GPU jobs.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import cv2
import numpy as np

cv2.setNumThreads(0)

_HERE = os.path.dirname(os.path.abspath(__file__))
_OFFICIAL = os.path.abspath(os.path.join(_HERE, '..', 'third_party', 'MUSES', 'MUSES'))
_OURS = os.path.abspath(os.path.join(_HERE, '..', 'third_party', 'MUSES'))

TARGET_SHAPE = (1920, 1080)  # (w, h)

# ---- parameter sets ---------------------------------------------------------
DGF = {
    'lidar':        dict(motion_compensation=True,  kernel=(7, 7)),
    'event_camera': dict(motion_compensation=None,  kernel=(3, 3)),
    'radar':        dict(motion_compensation=True,  kernel=(9, 9)),
}
# Our existing baseline (each verified bit-exactly against projected_to_rgb/)
OURS_PS = {
    'lidar':        dict(motion_compensation=False, kernel=(2, 2)),
    'event_camera': dict(motion_compensation=None,  kernel=(2, 2)),
    'radar':        dict(motion_compensation=True,  kernel=(9, 9)),
}
# LiDAR-only sets (see docstring): same projection, different point enlargement.
MC2 = {
    'lidar':        dict(motion_compensation=True,  kernel=(2, 2)),
}
MC7NEAR = {
    'lidar':        dict(motion_compensation=True,  kernel=(7, 7), mode='near'),
}
PARAMSETS = {'dgfusion': DGF, 'ours': OURS_PS, 'mc2': MC2, 'mc7near': MC7NEAR}

# Height-channel offset for lidar dilation. The devkit uses 255; DGFusion uses 50.
# Only needs to exceed |min height| so cv2.dilate's max-op ranks real points above
# background(0); identical results for any offset > |min z|. We use the devkit's.
_HEIGHT_OFFSET = 255.0

ENGINE_OF = {'lidar': 'official', 'radar': 'official', 'event_camera': 'ours'}

_M = {}  # per-process module/function cache


def _init(engine, muses_root):
    cv2.setNumThreads(0)  # workers are forked; re-assert in case of spawn
    sys.path.insert(0, _OFFICIAL if engine == 'official' else _OURS)
    if engine == 'official':
        from processing.utils import (load_muses_calibration_data,
                                      rescale_and_shift_image, enlarge_points_in_image)
        from processing.lidar_processing import (load_lidar_projection,
                                                 load_points_in_image_lidar)
        from processing.radar_processing import load_radar_projection
        _M.update(calib=load_muses_calibration_data(muses_root),
                  rescale=rescale_and_shift_image, dilate=enlarge_points_in_image,
                  lidar=load_lidar_projection, points=load_points_in_image_lidar,
                  radar=load_radar_projection)
    else:
        from processing.utils_muses import (load_muses_calibration_data,
                                            enlarge_points_in_image)
        from processing.event_camera_processing import load_event_camera_projection
        _M.update(calib=load_muses_calibration_data(muses_root),
                  dilate=enlarge_points_in_image, event=load_event_camera_projection)


def splat_nearest(uv, points, kernel_shape, target_shape=(1920, 1080)):
    """Splat lidar points so the NEAREST point wins each pixel, all 3 channels from it.

    Counterpart of cv2.dilate-based enlargement (per-channel max), which lets a far
    point win a pixel and mixes channels from different points. Same inputs as
    create_image_from_point_cloud: uv (2, N) float pixel coords (row uv[1], col
    uv[0]) and points (N, >=4) rows [x, y, z, intensity, ...].

    Each point paints the exact footprint of cv2.dilate(np.ones(kernel_shape))
    with its default anchor (k//2): rows/cols s + k//2 - (k-1) .. s + k//2.
    When several points paint one pixel, the smallest-range point wins; ties go to
    the smaller point index (deterministic). Empty pixels stay 0.

    Args:
        uv (np.array): (2, N) UV image coordinates (from load_points_in_image_lidar).
        points (np.array): (N, >=4) point cloud rows x, y, z, intensity, ...
        kernel_shape (tuple): (kh, kw) splat window.
        target_shape (tuple): (w, h) target size in pixels, devkit convention.

    Returns:
        np.array: (h, w, 3) float32 image; ch0=range, ch1=intensity, ch2=height.
    """
    w, h = target_shape
    kh, kw = int(kernel_shape[0]), int(kernel_shape[1])
    u = uv[0].astype(int)          # col, same rounding as create_image_from_point_cloud
    v = uv[1].astype(int)          # row
    n = u.size
    rng = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2 + points[:, 2] ** 2)
    intensity = points[:, 3]
    height = points[:, 2]

    # Offsets matching cv2.dilate's default anchor: dv, du in [k//2-(k-1), k//2]
    dv = np.arange(kh // 2 - (kh - 1), kh // 2 + 1)
    du = np.arange(kw // 2 - (kw - 1), kw // 2 + 1)
    dv, du = np.meshgrid(dv, du, indexing='ij')
    dv, du = dv.ravel(), du.ravel()

    rr = v[:, None] + dv[None, :]           # (n, K) row of each painted pixel
    cc = u[:, None] + du[None, :]           # (n, K) col of each painted pixel
    inb = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    flat = (rr[inb] * w + cc[inb]).astype(np.int64)
    pt = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], rr.shape)[inb]
    rv = np.broadcast_to(rng[:, None], rr.shape)[inb]

    # Winner per pixel: smallest range, ties -> smallest point index (stable order)
    order = np.lexsort((pt, rv, flat))      # primary flat, then rv, then pt
    sflat = flat[order]
    first = np.empty(sflat.size, dtype=bool)
    if sflat.size:                          # empty guard: frame with no points
        first[0] = True
        first[1:] = sflat[1:] != sflat[:-1]
    win = order[first]                      # winning entry (index into the arrays above)
    wflat = sflat[first]                    # winning pixel (flattened)
    wpt = pt[win]                           # winning point index

    img = np.zeros((h, w, 3), dtype=np.float32)
    flat_view = img.reshape(-1, 3)
    flat_view[wflat, 0] = rv[win]
    flat_view[wflat, 1] = intensity[wpt]
    flat_view[wflat, 2] = height[wpt]
    return img


def render_lidar(muses_root, entry, p):
    """Project one MUSES lidar frame to the RGB plane; everything before the save.

    Shared by project_one and tools/smoke_project_muses_lidar.py so both run the
    exact same computation. Requires _init('official', ...) beforehand. p is a
    PARAMSETS['<set>']['lidar'] dict: motion_compensation, kernel and an optional
    mode='near' (nearest-point splat; otherwise the historical max-dilation with
    the ±_HEIGHT_OFFSET trick on the height channel).

    Returns:
        np.array: (1080, 1920, 3) float32 image (ch0=range, ch1=intensity,
        ch2=height); encode with _M['rescale'](img, 150, 100) before writing.
    """
    lidar_path = os.path.join(muses_root, entry['path_to_lidar'])
    if p.get('mode') == 'near':
        uv, points = _M['points'](lidar_path, _M['calib'], entry,
                                  p['motion_compensation'], muses_root, TARGET_SHAPE)
        return splat_nearest(uv, points, p['kernel'], TARGET_SHAPE)
    img = _M['lidar'](lidar_path, _M['calib'], entry,
                      p['motion_compensation'], muses_root, TARGET_SHAPE,
                      enlarge_lidar_points=False)   # dilate below, like DGFusion
    mask = img[:, :, 2] != 0.
    img[mask, 2] += _HEIGHT_OFFSET
    img = _M['dilate'](img, kernel_shape=p['kernel'])
    mask_d = img[:, :, 2] != 0.
    img[mask_d, 2] -= _HEIGHT_OFFSET
    return img


def project_one(args):
    muses_root, out_folder, entry, modality, p, overwrite = args
    try:
        if modality == 'lidar':
            rel = entry['path_to_lidar']
            out = os.path.join(muses_root, out_folder, rel.replace('.bin', '.png'))
            if not overwrite and os.path.exists(out):
                return ('skip', rel, None)
            img = render_lidar(muses_root, entry, p)
            png = _M['rescale'](img, 150, 100)

        elif modality == 'radar':
            rel = entry['path_to_radar']
            out = os.path.join(muses_root, out_folder, rel)
            if not overwrite and os.path.exists(out):
                return ('skip', rel, None)
            img = _M['radar'](os.path.join(muses_root, rel), _M['calib'], entry,
                              p['motion_compensation'], muses_root, TARGET_SHAPE,
                              enlarge_radar_points=False)
            img = _M['dilate'](img, kernel_shape=p['kernel'])
            png = _M['rescale'](img, 150, 100)

        elif modality == 'event_camera':
            rel = entry['path_to_event_camera']
            out = os.path.join(muses_root, out_folder, rel.replace('.h5', '.png'))
            if not overwrite and os.path.exists(out):
                return ('skip', rel, None)
            # accumulate_us=0 -> whole file -> the intended "last 30 ms" (see docstring)
            img = _M['event'](os.path.join(muses_root, rel), _M['calib'], TARGET_SHAPE,
                              enlarge_event_camera_points=False, accumulate_us=0)
            png = _M['dilate'](img, kernel_shape=p['kernel'])
        else:
            raise ValueError(modality)

        assert png.shape == (1080, 1920, 3), f'bad shape {png.shape}'
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = f'{out}.{os.getpid()}.tmp.png'  # keep .png so cv2 picks a writer
        assert cv2.imwrite(tmp, png), 'imwrite failed'
        os.replace(tmp, out)
        return ('ok', rel, None)
    except Exception:
        return ('fail', modality, traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--muses_root', default='/ailab_mat2/dataset/MUSES')
    ap.add_argument('--output_folder', default='projected_to_rgb_dgf')
    ap.add_argument('--paramset', default='dgfusion', choices=list(PARAMSETS))
    ap.add_argument('--modalities', default='lidar,radar')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    assert a.output_folder != 'projected_to_rgb', 'refusing to overwrite the baseline'
    mods = a.modalities.split(',')
    unknown = [m for m in mods if m not in ENGINE_OF]
    assert not unknown, f'unknown modalities {unknown} (known: {sorted(ENGINE_OF)})'
    params = PARAMSETS[a.paramset]
    missing = [m for m in mods if m not in params]
    if missing:
        ap.error(f"--paramset '{a.paramset}' only defines {sorted(params)}; it has no "
                 f"parameters for {missing}. Run those modalities with a set that "
                 f"defines them (e.g. 'dgfusion' or 'ours').")
    engines = {ENGINE_OF[m] for m in mods}
    assert len(engines) == 1, (f'mixed engines {engines}: run lidar/radar in one '
                               f'invocation and event_camera in another')
    engine = engines.pop()

    _init(engine, a.muses_root)  # also validates imports before forking
    if engine == 'official':
        from processing.utils import load_meta_data
    else:
        from processing.utils_muses import load_meta_data
    meta = load_meta_data(a.muses_root)
    entries = list(meta.values())
    if a.limit:
        entries = entries[:a.limit]

    jobs = [(a.muses_root, a.output_folder, e, m, params[m], a.overwrite)
            for m in mods for e in entries]
    print(f'engine={engine} paramset={a.paramset} {[(m, params[m]) for m in mods]}')
    print(f'{len(entries)} entries x {len(mods)} = {len(jobs)} jobs, workers={a.workers}'
          f' -> {a.muses_root}/{a.output_folder}', flush=True)

    n_ok = n_skip = n_fail = 0
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(engine, a.muses_root)) as ex:
        futs = [ex.submit(project_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            st, rel, tb = f.result()
            n_ok += st == 'ok'; n_skip += st == 'skip'; n_fail += st == 'fail'
            if st == 'fail':
                print(f'FAIL {rel}\n{tb}', flush=True)
            if i % 250 == 0 or i == len(futs):
                print(f'[{i}/{len(futs)}] ok={n_ok} skip={n_skip} fail={n_fail}', flush=True)
    print(f'DONE ok={n_ok} skip={n_skip} fail={n_fail}')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
