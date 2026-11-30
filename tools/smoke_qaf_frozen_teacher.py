"""[QAF-ST FROZEN] EMATeacher.load_frozen 검사 — 데이터·체크포인트 없이 CPU 에서 실행.

확인: (1) 학습 대상 파라미터와 버퍼가 체크포인트 값으로 실림 (2) 학생 가중치는 바뀌지 않음
(3) frozen 파라미터의 저장소 공유 유지 (4) update() 가 교사를 바꾸지 않음 (5) 교사 출력 = 원 모델 출력
(6) 학습 파라미터가 빠진 체크포인트는 중단 (7) 기본(EMA) 경로는 그대로 갱신됨.
"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semseg.models.reliadino import p46 as P46


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = nn.Linear(4, 4)
        self.head = nn.Linear(4, 3)
        self.bn = nn.BatchNorm1d(3)
        for p in self.bb.parameters():
            p.requires_grad_(False)

    def forward(self, x, flag=True):
        return (self.bn(self.head(self.bb(x[0]))),)


def main():
    torch.manual_seed(0)
    stu = Toy()
    torch.manual_seed(1)
    tea = Toy()
    tea.bb.load_state_dict(stu.bb.state_dict())
    tea.bn.running_mean.fill_(0.7)
    stu_before = copy.deepcopy(stu.state_dict())

    t = P46.EMATeacher(stu, alpha=0.996)
    sd = {'module.' + k: v for k, v in tea.state_dict().items()}
    n_p, n_b = t.load_frozen(sd)
    assert n_p == t.n_ema == 4 and n_b == 3, (n_p, n_b)
    assert all(torch.equal(v, stu_before[k]) for k, v in stu.state_dict().items()), '학생이 바뀜'
    assert torch.equal(t.ema.head.weight, tea.head.weight)
    assert torch.equal(t.ema.bn.running_mean, tea.bn.running_mean)
    assert t.ema.bb.weight.data_ptr() == stu.bb.weight.data_ptr(), 'frozen 공유 깨짐'

    with torch.no_grad():
        stu.head.weight.add_(1.0)
    t.update(5)
    assert torch.equal(t.ema.head.weight, tea.head.weight), 'frozen 인데 갱신됨'

    x = torch.randn(5, 4)
    tea.eval()
    assert torch.allclose(t([x]), tea([x])[0]), '교사 출력 불일치'

    bad = dict(sd)
    bad.pop('module.head.bias')
    try:
        P46.EMATeacher(stu).load_frozen(bad)
    except RuntimeError:
        pass
    else:
        raise AssertionError('학습 파라미터 누락을 잡지 못함')

    t2 = P46.EMATeacher(stu, alpha=0.5)
    w0 = t2.ema.head.weight.clone()
    with torch.no_grad():
        stu.head.weight.add_(1.0)
    t2.update(5)
    assert not torch.equal(t2.ema.head.weight, w0), '기본(EMA) 경로가 갱신되지 않음'
    print('FROZEN_TEACHER_SMOKE_OK')


if __name__ == '__main__':
    main()
