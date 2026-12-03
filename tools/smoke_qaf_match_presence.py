"""QAF 자기 교사 MATCH_PRESENCE 입력 검사. 데이터셋·가중치 없이 CPU에서 실행한다.

교사 입력 = 학생에게 남아 있는 센서는 clean, 제거된 센서는 학생과 같은 값(0 채움)인지 확인한다.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semseg.datasets.degrade import Degrader
from train_reliadino import _qaf_match_presence


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    modals = ['img', 'depth', 'event', 'lidar']
    torch.manual_seed(0)
    clean = [torch.rand(16, 3, 32, 32) + float(m + 1) for m in range(4)]
    clean_before = [x.clone() for x in clean]
    # 센서마다 확률 0.5 로 손상, 손상된 것의 절반은 제거 → 제거·열화·온전이 모두 섞인다.
    student, labels = Degrader(
        cfg={'p_per_modal': 0.5, 'missing_frac': 0.5}, seed=3)(clean, modals)
    presence = labels['presence']
    removed = presence < 0.5
    degraded = (presence > 0.5) & (labels['severity'] > 0)
    check(bool(removed.any()), '검사 표본에 제거된 센서가 없음(seed 조정 필요)')
    check(bool(degraded.any()), '검사 표본에 열화된 센서가 없음(seed 조정 필요)')
    check(bool((~removed & ~degraded).any()), '검사 표본에 온전한 센서가 없음(seed 조정 필요)')

    teacher = _qaf_match_presence(clean, student, presence)
    for m in range(4):
        keep = ~removed[:, m]
        check(torch.equal(teacher[m][keep], clean[m][keep]),
              f'센서 {m}: 남아 있는 센서의 교사 입력이 clean 이 아님')
        check(torch.equal(teacher[m][~keep], student[m][~keep]),
              f'센서 {m}: 제거된 센서의 교사 입력이 학생과 다름')
        if bool((~keep).any()):
            check(torch.count_nonzero(teacher[m][~keep]) == 0,
                  f'센서 {m}: 제거된 센서의 교사 입력이 0 이 아님')
        deg = degraded[:, m]
        if bool(deg.any()):
            check(not torch.equal(teacher[m][deg], student[m][deg]),
                  f'센서 {m}: 열화된 센서에서 교사와 학생 입력이 같음')
        check(teacher[m].dtype == clean[m].dtype and teacher[m].shape == clean[m].shape,
              f'센서 {m}: dtype/shape 변경')

    # 제거가 하나도 없으면 교사 입력은 clean 과 같다(기존 동작과 등가).
    all_present = torch.ones_like(presence)
    same = _qaf_match_presence(clean, student, all_present)
    check(all(torch.equal(a, b) for a, b in zip(same, clean)),
          '제거가 없을 때 교사 입력이 clean 과 다름')
    # 전부 제거면 교사 입력은 학생과 같다.
    none = _qaf_match_presence(clean, student, torch.zeros_like(presence))
    check(all(torch.equal(a, b) for a, b in zip(none, student)),
          '전부 제거일 때 교사 입력이 학생과 다름')

    check(all(torch.equal(a, b) for a, b in zip(clean, clean_before)),
          '입력 clean 리스트가 제자리 수정됨')
    n_rm, n_dg = int(removed.sum()), int(degraded.sum())
    print(f'OK: MATCH_PRESENCE 입력 검사 통과 (제거 {n_rm}, 열화 {n_dg}, 전체 {presence.numel()})')


if __name__ == '__main__':
    main()
