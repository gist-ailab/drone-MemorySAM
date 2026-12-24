#!/usr/bin/env python3
"""[DRN-261223-01] 줄인 GT 에 유효 칸이 없는 조각에서 보조 손실이 nan 으로 찍히지 않는지 확인한다(CPU, 몇 초).

실행: python -I tools/smoke_ce_ignore255.py
  N1 유효 화소가 있으면 F.cross_entropy(ignore_index=255) 와 값 · 기울기가 비트 단위로 같다.
  N2 유효 화소가 없으면 값 0 · 기울기 0. 옛 식은 값만 nan 이고 기울기는 똑같이 0 이다(= 학습은 바뀌지 않는다).
  N3 융합 모듈 끝단: 유효 28 화소(1/4 로 줄이면 0 칸)인 GT 에서 aux_ce 가 유한하고, 모든 파라미터의 기울기가 옛 식과 같다.
  N4 같은 모듈, 보통 GT 에서 aux_ce 와 모든 기울기가 옛 식과 비트 단위로 같다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semseg.models.reliadino import fusion as FU  # noqa: E402


def old_ce(logits, target):
    return F.cross_entropy(logits, target, ignore_index=255)


def value_and_grad(fn, logits, target):
    x = logits.clone().requires_grad_(True)
    loss = fn(x, target)
    loss.backward()
    return loss.detach(), x.grad


def test_n1_n2():
    g = torch.Generator().manual_seed(7)
    for shape in ((1, 19, 8, 16), (2, 25, 32, 32), (3, 4, 5, 7)):
        x = torch.randn(shape, generator=g)
        t = torch.randint(0, shape[1], (shape[0], *shape[2:]), generator=g)
        t[torch.rand(t.shape, generator=g) < 0.5] = 255
        assert bool((t != 255).any()) and bool((t == 255).any())
        (va, ga), (vb, gb) = value_and_grad(FU.ce_ignore255, x, t), value_and_grad(old_ce, x, t)
        assert torch.equal(va, vb) and torch.equal(ga, gb), shape
        one = torch.full_like(t, 255)
        one[0, 0, 0] = 1                                    # 유효 1 화소도 옛 식 그대로
        (va, ga), (vb, gb) = value_and_grad(FU.ce_ignore255, x, one), value_and_grad(old_ce, x, one)
        assert torch.equal(va, vb) and torch.equal(ga, gb), shape
        none = torch.full_like(t, 255)
        (va, ga), (vb, gb) = value_and_grad(FU.ce_ignore255, x, none), value_and_grad(old_ce, x, none)
        assert float(va) == 0.0 and torch.count_nonzero(ga) == 0
        assert torch.isnan(vb) and torch.count_nonzero(gb) == 0, '옛 식의 기울기가 0 이 아니면 학습이 달라진다'
    print('N1 PASS  N2 PASS')


def run_fusion(net, feats, gt, ce):
    keep = FU.ce_ignore255
    FU.ce_ignore255 = ce
    try:
        torch.manual_seed(11)
        net.zero_grad(set_to_none=True)
        fused, aux = net(feats, gt)
        (fused.square().mean() + 0.5 * aux['aux_ce']).backward()
    finally:
        FU.ce_ignore255 = keep
    grads = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
    return aux['aux_ce'].detach(), grads


def test_n3_n4():
    torch.manual_seed(3)
    net = FU.ReliabilityGatedFusion(dim=32, num_classes=19, num_modalities=3, num_layers=1,
                                    num_heads=4, aux_hidden=32, calibrate=False).train()
    feats = [torch.randn(1, 32, 8, 16) for _ in range(3)]
    few = torch.full((1, 128, 256), 255, dtype=torch.long)
    few[0, 41:43, 81:84] = 7                                # 1/4 격자(4 의 배수)를 비켜 간 화소들
    few[0, 45:47, 85:88] = 7
    few[0, 49:51, 89:92] = 7
    few[0, 53:55, 93:96] = 7
    few[0, 57:59, 97:99] = 7
    assert int((few != 255).sum()) == 28
    assert int((few[:, ::4, ::4] != 255).sum()) == 0
    new, g_new = run_fusion(net, feats, few, FU.ce_ignore255)
    old, g_old = run_fusion(net, feats, few, old_ce)
    assert float(new) == 0.0 and torch.isnan(old), (new, old)
    assert g_new.keys() == g_old.keys() and g_new
    assert all(torch.isfinite(v).all() and torch.equal(v, g_old[n]) for n, v in g_new.items())
    print('N3 PASS', len(g_new), '개 파라미터의 기울기가 옛 식과 같음')
    full = torch.randint(0, 19, (1, 128, 256))
    full[0, :40] = 255
    new, g_new = run_fusion(net, feats, full, FU.ce_ignore255)
    old, g_old = run_fusion(net, feats, full, old_ce)
    assert torch.equal(new, old) and torch.isfinite(new) and float(new) > 0
    assert g_new.keys() == g_old.keys() and all(torch.equal(v, g_old[n]) for n, v in g_new.items())
    assert any('aux' in n and torch.count_nonzero(v) for n, v in g_new.items()), '보조 손실이 실제로 기울기를 준다'
    print('N4 PASS')


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_n1_n2()
    test_n3_n4()
    print('ALL PASS')
