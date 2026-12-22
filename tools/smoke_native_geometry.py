#!/usr/bin/env python3
"""CPU smoke for DRN-261222-03/04 native MUSES training geometry."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semseg.augmentations_mm import (  # noqa: E402
    Compose, Normalize, RandomColorJitter, RandomGaussianBlur,
    RandomHorizontalFlip, RandomShortSideResizeCrop, UnpadToNative,
    get_train_augmentation,
)
from semseg.datasets.muses import MUSES  # noqa: E402


def sample(h, w, channels=3):
    g = torch.Generator().manual_seed(23)
    return {
        'img': torch.randint(0, 256, (channels, h, w), generator=g, dtype=torch.uint8),
        'lidar': torch.randint(0, 5, (1, h, w), generator=g, dtype=torch.uint8),
        'mask': torch.randint(0, 6, (1, h, w), generator=g, dtype=torch.uint8),
    }


def clone(s):
    return {k: v.clone() for k, v in s.items()}


def seeded(aug, s, seed=41):
    random.seed(seed)
    torch.manual_seed(seed)
    out = aug(clone(s))
    return out, random.getstate(), torch.get_rng_state()


class PreviousCrop:
    """Standalone copy of the prior default RandomResizedCrop algorithm."""
    def __init__(self, size, fill):
        self.size, self.fill = size, fill

    def __call__(self, sample):
        h, w = sample['img'].shape[1:]
        th, tw = self.size
        ratio = random.random() * 1.5 + 0.5
        target = int(th * ratio), int(tw * 4 * ratio)
        factor = min(max(target) / max(h, w), min(target) / min(h, w))
        nh, nw = int(h * factor + 0.5), int(w * factor + 0.5)
        for k, v in sample.items():
            interp = TF.InterpolationMode.NEAREST if k == 'mask' else TF.InterpolationMode.BILINEAR
            sample[k] = TF.resize(v, (nh, nw), interp)
        y = random.randint(0, max(nh - th, 0) + 1)
        x = random.randint(0, max(nw - tw, 0) + 1)
        for k, v in sample.items():
            v = v[:, y:y + th, x:x + tw]
            if v.shape[1:] != self.size:
                v = TF.pad(v, [0, 0, tw - v.shape[2], th - v.shape[1]],
                           fill=self.fill if k == 'mask' else 0)
            sample[k] = v
        return sample


def test_g1():
    size = [96, 96]
    s = sample(150, 150)
    baseline = Compose([
        RandomColorJitter(p=0.2), RandomHorizontalFlip(p=0.5),
        RandomGaussianBlur((3, 3), p=0.2), PreviousCrop(size, 255),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    runs = [seeded(get_train_augmentation(size, 255, cfg), s)
            for cfg in ({'NAME': 'MUSES'}, {'NAME': 'MUSES', 'TRAIN_GEOMETRY': 'square'})]
    runs.append(seeded(baseline, s))
    for a, b in zip(runs, runs[1:]):
        assert all(torch.equal(a[0][k], b[0][k]) for k in s)
        assert a[1] == b[1] and torch.equal(a[2], b[2])
    print('G1 PASS')


def native_sample():
    s = sample(1080, 1920, channels=1)
    return s, {k: MUSES._pad_to_square(v, 255 if k == 'mask' else 0)
               for k, v in s.items()}


def test_g2_g3():
    native, padded = native_sample()
    unpadded = UnpadToNative((1080, 1920), 255)(clone(padded))
    assert all(torch.equal(native[k], unpadded[k]) for k in native)
    assert all(torch.equal(native[k], UnpadToNative((1080, 1920))(clone(native))[k]) for k in native)
    bad = clone(padded)
    bad['lidar'][0, 0, 0] = 1
    try:
        UnpadToNative((1080, 1920))(bad)
        raise AssertionError('nonzero loader padding accepted')
    except ValueError:
        pass
    print('G2 PASS')

    for short in (512, 1024, 2048):
        random.seed(7)
        out = RandomShortSideResizeCrop([short], [512, 1024], 255)(clone(native))
        assert all(v.shape == (1, 512, 1024) for v in out.values())
        if short == 512:
            # 1920 * 512 / 1080 rounds to 910, leaving 114 columns of padding.
            assert torch.all(out['mask'][:, :, 910:] == 255)
            assert all(torch.count_nonzero(out[k][:, :, 910:]) == 0 for k in ('img', 'lidar'))
        if short == 2048:
            assert torch.count_nonzero(out['mask'] == 255) == 0
            nh, nw = int(1080 * (2048 / 1080) + 0.5), int(1920 * (2048 / 1080) + 0.5)
            assert (nh, nw) == (2048, 3641)
            random.seed(7)
            assert random.choice([2048]) == 2048
            y, x = random.randint(0, nh - 512), random.randint(0, nw - 1024)
            for k, v in native.items():
                interp = TF.InterpolationMode.NEAREST if k == 'mask' else TF.InterpolationMode.BILINEAR
                expected = TF.resize(v, (nh, nw), interp)[:, y:y + 512, x:x + 1024]
                assert torch.equal(out[k], expected), k
    print('G3 PASS')


def test_g4_g5():
    cfg = {'NAME': 'MUSES', 'TRAIN_GEOMETRY': 'native_crop',
           'NATIVE_HW': [1080, 1920], 'NATIVE_SHORT_SIDES': [512, 1024, 2048],
           'NATIVE_CROP': [512, 1024]}
    raw = sample(1080, 1920)
    padded = {k: MUSES._pad_to_square(v, 255 if k == 'mask' else 0)
              for k, v in raw.items()}
    aug = get_train_augmentation([768, 768], 255, cfg)
    a, ar, at = seeded(aug, padded)
    b, br, bt = seeded(aug, padded)
    assert all(torch.equal(a[k], b[k]) and a[k].shape[-2:] == (512, 1024) for k in a)
    assert ar == br and torch.equal(at, bt)
    square, _, _ = seeded(get_train_augmentation([768, 768], 255, {'NAME': 'MUSES'}), padded)
    assert all(v.shape[-2:] == (768, 768) for v in square.values())
    print('G4 PASS')
    for change in ({'TRAIN_GEOMETRY': 'bogus'}, {'NATIVE_CROP': [500, 1024]},
                   {'TRAIN_SCALE_RANGE': [0.5, 2.0]}):
        invalid = dict(cfg, **change)
        try:
            get_train_augmentation([768, 768], 255, invalid)
            raise AssertionError(f'invalid config accepted: {change}')
        except ValueError:
            pass
    print('G5 PASS')


def test_g6():
    from tools.smoke_hires_adapter import _base_cfg, _hires_block, _taps_block
    from semseg.models.reliadino.model import build_reliadino
    for enabled in (False, True):
        cfg = _base_cfg(64)
        cfg['DATASET']['MODALS'] = ['img', 'depth']
        cfg['TRAIN']['IMAGE_SIZE'] = [64, 128]
        cfg['MODEL']['HIRES_ADAPTER'] = _hires_block()
        cfg['MODEL']['TAPS'] = _taps_block()
        cfg['MODEL']['SGA'] = {'ENABLE': enabled, 'GUIDE': 'side', 'PASS': 'offsets',
                               'PLACEMENT': 'inblock', 'DIM': 8, 'STRUCT_DIM': 16}
        torch.manual_seed(123)
        net = build_reliadino(cfg, 6).train()
        x = [torch.randn(1, 3, 64, 128) for _ in range(2)]
        logits, _, aux = net(x, True, gt_mask=torch.zeros(1, 64, 128, dtype=torch.long))
        loss = logits.square().mean() + sum(v.mean() for v in aux.values() if torch.is_tensor(v))
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in net.parameters())
    print('G6 PASS')


def changed_keys(a, b, prefix=''):
    keys = set(a) | set(b)
    out = set()
    for key in keys:
        path = f'{prefix}.{key}' if prefix else key
        if key not in a or key not in b:
            out.add(path)
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            out |= changed_keys(a[key], b[key], path)
        elif a[key] != b[key]:
            out.add(path)
    return out


def test_g7():
    stem = 'muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9'
    src = ROOT / 'configs' / f'amphibious-{stem}singlepass_s2_768.yaml'
    reference = yaml.safe_load(src.read_text())
    loaded = {}
    geo = {'DATASET.TRAIN_GEOMETRY', 'DATASET.NATIVE_HW',
           'DATASET.NATIVE_SHORT_SIDES', 'DATASET.NATIVE_CROP', 'SAVE_DIR'}
    for server in ('amphibious', 'dronedemo'):
        for kind in ('singlepass', 'sgaSideL'):
            path = ROOT / 'configs' / f'{server}-{stem}{kind}_s2_dgfgeo.yaml'
            cfg = yaml.safe_load(path.read_text())
            loaded[(server, kind)] = cfg
            expected = geo | ({'MODEL.SGA'} if kind == 'sgaSideL' else set())
            if server == 'dronedemo':
                expected |= {'DATASET.ROOT', 'TEST.FILE'}
            assert changed_keys(reference, cfg) == expected, (path, changed_keys(reference, cfg))
            assert cfg['TRAIN']['IMAGE_SIZE'] == [768, 768]
            assert cfg['DATASET']['NATIVE_SHORT_SIDES'] == [512, 614, 716, 819, 921, 1024,
                1126, 1228, 1331, 1433, 1536, 1638, 1740, 1843, 1945, 2048]
            if kind == 'sgaSideL':
                assert cfg['MODEL']['SGA'] == {'ENABLE': True, 'GUIDE': 'side',
                    'PASS': 'offsets', 'PLACEMENT': 'inblock', 'DIM': 32, 'STRUCT_DIM': 128}
    assert changed_keys(loaded[('amphibious', 'singlepass')],
                        loaded[('amphibious', 'sgaSideL')]) == {'MODEL.SGA', 'SAVE_DIR'}
    for kind in ('singlepass', 'sgaSideL'):
        assert changed_keys(loaded[('amphibious', kind)], loaded[('dronedemo', kind)]) == {
            'DATASET.ROOT', 'TEST.FILE', 'SAVE_DIR'}
    print('G7 PASS')


def main():
    torch.set_num_threads(2)
    test_g1()
    test_g2_g3()
    test_g4_g5()
    test_g6()
    test_g7()
    print('ALL PASS')


if __name__ == '__main__':
    main()
