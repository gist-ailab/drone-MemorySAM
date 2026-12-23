#!/usr/bin/env python3
"""CPU smoke for DRN-261223-02 DGFusion-matching sparse input handling."""
from __future__ import annotations

import contextlib
import io
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semseg.augmentations_mm import (  # noqa: E402
    DilatePoints, _point_dilation_cfg, _resize_sparse, _sparse_resample_cfg,
    get_train_augmentation, get_val_augmentation,
)


def synth(h, w, seed):
    """합성 표본: img·depth·event·lidar = uint8 [3,H,W], mask = uint8 [1,H,W]."""
    g = torch.Generator().manual_seed(seed)
    keys = ('img', 'depth', 'event', 'lidar')
    s = {k: torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8) for k in keys}
    s['mask'] = torch.randint(0, 6, (1, h, w), generator=g, dtype=torch.uint8)
    return s


def clone(s):
    return {k: v.clone() for k, v in s.items()}


def pil_nearest(v, size):
    """(C,H,W) uint8 → PIL NEAREST 로 size=(nH,nW) 축소 (채널을 RGB 로 묶어 축소)."""
    img = Image.fromarray(v.permute(1, 2, 0).numpy(), mode='RGB')
    img = img.resize((size[1], size[0]), Image.NEAREST)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def test_d1():
    v = synth(257, 257, 7)['lidar']
    for size in ((126, 126), (257, 257), (500, 500)):
        ours = _resize_sparse(v, size, 'nearest')
        expected = pil_nearest(v, size)
        assert ours.dtype == torch.uint8
        for c in range(3):
            assert torch.equal(ours[c], expected[c]), (size, c)
    print('D1 PASS')


def test_d2():
    s = synth(64, 64, 11)
    for k in ('lidar', 'event'):
        s[k] = torch.zeros_like(s[k])
    # 희소 점 — 모서리·가장자리(테두리)에도 둔다.
    pts = [(0, 0), (0, 63), (63, 0), (63, 63), (0, 32), (32, 0), (3, 5), (30, 40), (60, 61)]
    for i, (y, x) in enumerate(pts):
        s['lidar'][i % 3, y, x] = 30 + i
        s['event'][(i + 1) % 3, y, x] = 200 - i
    before = clone(s)
    out = DilatePoints({'lidar': 3, 'event': 5})(s)
    for c in range(3):
        exp3 = cv2.dilate(before['lidar'][c].numpy(), np.ones((3, 3), np.uint8), iterations=1)
        exp5 = cv2.dilate(before['event'][c].numpy(), np.ones((5, 5), np.uint8), iterations=1)
        assert torch.equal(out['lidar'][c], torch.from_numpy(exp3)), ('lidar', c)
        assert torch.equal(out['event'][c], torch.from_numpy(exp5)), ('event', c)
    assert out['lidar'].dtype == torch.uint8 and out['event'].dtype == torch.uint8
    for k in ('img', 'depth', 'mask'):
        assert torch.equal(out[k], before[k]), k
    print('D2 PASS')


def test_d3():
    native_cfg = {'NAME': 'MUSES', 'TRAIN_GEOMETRY': 'native_crop',
                  'NATIVE_HW': [257, 257], 'NATIVE_SHORT_SIDES': [128], 'NATIVE_CROP': [128, 256]}
    cases = [
        ({'NAME': 'MUSES'}, 'train'),
        (native_cfg, 'train'),
        ({'NAME': 'MUSES'}, 'val'),
    ]
    for cfg, kind in cases:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            aug = (get_train_augmentation([128, 128], 255, cfg) if kind == 'train'
                   else get_val_augmentation([128, 128], cfg))
        assert not any(isinstance(t, DilatePoints) for t in aug.transforms), (cfg, kind)
        assert '[POINT-DILATION]' not in buf.getvalue(), (cfg, kind)
        assert '[SPARSE-RESAMPLE]' not in buf.getvalue(), (cfg, kind)
    print('D3 PASS')


def test_d4():
    s = synth(257, 257, 3)
    base = {'NAME': 'MUSES', 'TRAIN_GEOMETRY': 'native_crop',
            'NATIVE_HW': [257, 257], 'NATIVE_SHORT_SIDES': [128], 'NATIVE_CROP': [128, 256],
            'SPARSE_KEYS': ['depth', 'event', 'lidar'],
            'POINT_DILATION': {'lidar': 3, 'event': 3}}
    outs = []
    for mode in ('nearest', 'none'):
        random.seed(5)
        torch.manual_seed(5)
        aug = get_train_augmentation([128, 128], 255, dict(base, SPARSE_RESAMPLE=mode))
        outs.append(aug(clone(s)))
    on, off = outs
    for k in s:
        assert on[k].shape[-2:] == (128, 256), (k, tuple(on[k].shape))
        assert torch.isfinite(on[k].float()).all(), k
    # nearest 토글은 난수를 쓰지 않으므로 img·mask 는 완전히 같아야 한다.
    assert torch.equal(on['img'], off['img'])
    assert torch.equal(on['mask'], off['mask'])
    print('D4 PASS')


def test_d5():
    s = synth(1042, 1042, 13)
    cfg = {'NAME': 'DELIVER', 'SPARSE_RESAMPLE': 'nearest', 'POINT_DILATION': {'lidar': 3}}
    out = get_val_augmentation([1024, 1024], cfg)(clone(s))
    dil = np.stack([cv2.dilate(s['lidar'][c].numpy(), np.ones((3, 3), np.uint8), iterations=1)
                    for c in range(3)], axis=0)
    expected = pil_nearest(torch.from_numpy(dil), (1024, 1024)).float() / 255
    assert out['lidar'].shape == (3, 1024, 1024)
    assert torch.allclose(out['lidar'], expected, rtol=0, atol=1e-6)
    print('D5 PASS')


def test_d6():
    for bad in ({'lidar': 2}, {'img': 3}, 3):
        try:
            _point_dilation_cfg({'POINT_DILATION': bad})
            raise AssertionError(f'invalid POINT_DILATION accepted: {bad!r}')
        except ValueError:
            pass
    try:
        _sparse_resample_cfg({'SPARSE_RESAMPLE': 'bogus'})
        raise AssertionError('invalid SPARSE_RESAMPLE accepted')
    except ValueError:
        pass
    print('D6 PASS')


def main():
    torch.set_num_threads(2)
    test_d1()
    test_d2()
    test_d3()
    test_d4()
    test_d5()
    test_d6()
    print('ALL PASS')


if __name__ == '__main__':
    main()
