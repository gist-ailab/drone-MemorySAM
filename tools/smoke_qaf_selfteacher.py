"""[QAF-ST] 데이터와 체크포인트 없이 CPU에서 돌리는 손실·EMA 검사."""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_reliadino import (_qaf_aux_loss_sum, _qaf_feat_align, _qaf_kd_kl,
                              _qaf_kd_kl_masked, _qaf_pass_plan)
from semseg.models.reliadino import p46 as P46


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    t = torch.tensor([[[[2.0, -1.0], [0.5, 1.0]],
                       [[-1.0, 2.0], [1.0, -0.5]]]])
    s = torch.tensor([[[[0.5, 1.5], [-0.5, 0.0]],
                       [[1.5, -0.5], [0.5, 1.0]]]], requires_grad=True)
    full = torch.ones((1, 2, 2), dtype=torch.bool)
    check(torch.allclose(_qaf_kd_kl_masked(t, s, 2.0, full), _qaf_kd_kl(t, s, 2.0)),
          '전체 마스크 KL')
    empty = torch.zeros_like(full)
    zero = _qaf_kd_kl_masked(t, s, 2.0, empty)
    check(torch.isfinite(zero) and zero.item() == 0 and zero.requires_grad,
          '빈 마스크 KL 값/그래프')
    zero.backward(retain_graph=True)
    check(s.grad is not None and torch.all(s.grad == 0), '빈 마스크 KL backward')
    s.grad = None
    part = torch.tensor([[[True, False], [False, True]]])
    log_t = F.log_softmax(t / 2.0, dim=1)
    log_s = F.log_softmax(s / 2.0, dim=1)
    manual = ((log_t.exp() * (log_t - log_s)).sum(1) * part).sum() / 2 * 4
    check(torch.allclose(_qaf_kd_kl_masked(t, s, 2.0, part), manual), '부분 마스크 KL')
    resized = _qaf_kd_kl_masked(t[:, :, :1, :1], s, 2.0, full)
    check(torch.isfinite(resized), '교사 로짓 보간')

    sf = torch.tensor([[[[1.0]], [[0.0]]]], requires_grad=True)
    tf = torch.tensor([[[[1.0]], [[0.0]]]], requires_grad=True)
    m1 = torch.ones((1, 1, 1), dtype=torch.bool)
    check(torch.allclose(_qaf_feat_align(sf, tf, m1), torch.tensor(0.0)), '같은 특징')
    orth = torch.tensor([[[[0.0]], [[1.0]]]], requires_grad=True)
    value = _qaf_feat_align(sf, orth, m1)
    check(torch.allclose(value, torch.tensor(1.0)), '직교 특징')
    value.backward()
    check(sf.grad is not None and torch.any(sf.grad != 0), '학생 특징 gradient')
    check(orth.grad is None and tf.grad is None, '교사 특징 detach')
    sf2 = torch.tensor([[[[1.0, 1.0], [1.0, 1.0]],
                         [[0.0, 0.0], [0.0, 0.0]]]])
    tf2 = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]],
                         [[0.0, 1.0], [1.0, 1.0]]]])
    mask4 = torch.zeros((1, 4, 4), dtype=torch.bool)
    mask4[:, :2, :2] = True
    check(torch.allclose(_qaf_feat_align(sf2, tf2, mask4), torch.tensor(0.0)),
          '4×4→2×2 마스크 위치')
    check(_qaf_feat_align(sf2, tf2, torch.zeros_like(mask4)).item() == 0,
          '빈 특징 마스크')

    keys = ('rbma_cal_loss', 'aux_ce', 'gate_entropy', 'router_reg', 'cefr_reg',
            'ctd_ce', 'm2f_loss', 'router_ce', 'vicreg', 'rca_readout', 'fcr',
            'p43_mask_loss', 'p44_mutual_kl', 'p44_rel_corr', 'p44_hard_aux',
            'p45_fogstyle', 'p46_proto', 'p46_confmargin', 'p47_2_uni')
    aux = {key: torch.tensor(float(i + 1)) for i, key in enumerate(keys)}
    aux['qaf_identity_loss'] = torch.tensor(100.0)
    aux['qaf_quality_loss'] = torch.tensor(100.0)
    expected = sum((i + 1) * ({0: 0.2, 1: 0.3, 5: 0.4}.get(i, 1.0))
                   for i in range(len(keys)))
    z = torch.tensor(0.0)
    check(torch.allclose(_qaf_aux_loss_sum(aux, 0.2, 0.3, 0.4, z),
                         torch.tensor(expected)), '보조 손실 수동 합산')
    check(_qaf_aux_loss_sum({}, 0.2, 0.3, 0.4, z).item() == 0,
          '누락 키의 보조 손실')
    check(_qaf_pass_plan(True, False) == (False, True, True), '두 패스 계획')
    check(_qaf_pass_plan(True, True) == (True, False, False), '단일 패스 계획')

    class TinyStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.frozen = nn.Parameter(torch.tensor(2.0), requires_grad=False)
            self._last_fused_prehead = None

        def forward(self, inputs, flag):
            x = inputs[0]
            if not self.training:
                self._last_fused_prehead = (x * self.frozen).detach()
            return x * self.weight, None, {}

    student = TinyStudent()
    teacher = P46.EMATeacher(student, alpha=0.5)
    inp = [torch.ones((1, 1, 2, 2))]
    logits, fused = teacher(inp, return_fused=True)
    check(torch.allclose(logits, inp[0]) and torch.allclose(fused, inp[0] * 2),
          'EMA 로짓·특징 반환')
    check(teacher.ema._last_fused_prehead is None, 'EMA 진단 캐시 해제')
    check(isinstance(teacher(inp), torch.Tensor), '기본 EMA 로짓 반환')
    with torch.no_grad():
        student.weight.fill_(3.0)
        student.frozen.fill_(4.0)
    teacher.update(1)  # a=min(0.5, alpha): 학습 파라미터만 EMA
    check(teacher.n_ema == 1 and teacher.n_shared == 1, 'EMA 파라미터 분류')
    check(torch.allclose(teacher.ema.weight, torch.tensor(2.0)), 'EMA 학습 파라미터')
    check(teacher.ema.frozen.data_ptr() == student.frozen.data_ptr()
          and torch.allclose(teacher.ema.frozen, torch.tensor(4.0)),
          '동결 파라미터 저장소 공유')
    print('ALL PASS')


if __name__ == '__main__':
    main()
