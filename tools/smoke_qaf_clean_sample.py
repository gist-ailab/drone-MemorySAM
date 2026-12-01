"""QAF 단일 패스 표본 복원 검사. 데이터셋·가중치 없이 CPU에서 실행한다."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semseg.datasets.degrade import Degrader
from train_reliadino import _qaf_restore_clean_samples


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    modals = ['img', 'depth', 'event']
    clean = [torch.full((4, 2, 32, 32), float(m + 1)) for m in range(3)]
    degraded, labels = Degrader(
        cfg={'p_per_modal': 1.0, 'missing_frac': 1.0}, seed=17)(clean, modals)
    clean_before = [x.clone() for x in clean]
    degraded_before = [x.clone() for x in degraded]
    labels_before = {key: value.clone() for key, value in labels.items()}

    keep = torch.tensor([True, False, True, False])
    restored, restored_labels = _qaf_restore_clean_samples(
        clean, degraded, labels, keep)
    for m in range(3):
        check(torch.equal(restored[m][keep], clean[m][keep]),
              f'센서 {m}: 선택된 표본이 clean이 아님')
        check(torch.equal(restored[m][~keep], degraded[m][~keep]),
              f'센서 {m}: 나머지 표본이 손상본과 다름')
    for key in ('severity', 'op', 'mask', 'mask16'):
        check(torch.count_nonzero(restored_labels[key][keep]) == 0,
              f'{key}: clean 라벨이 0이 아님')
    check(torch.all(restored_labels['presence'][keep] == 1),
          'presence: clean 라벨이 1이 아님')
    for key in labels:
        check(torch.equal(restored_labels[key][~keep], labels[key][~keep]),
              f'{key}: 나머지 표본의 라벨이 변경됨')

    none, none_labels = _qaf_restore_clean_samples(
        clean, degraded, labels, torch.zeros(4, dtype=torch.bool))
    check(none is degraded and none_labels is labels, '전부 false이면 입력을 그대로 반환')
    check(all(torch.equal(a, b) for a, b in zip(none, degraded)),
          '전부 false인 손상본 값')

    all_clean, all_labels = _qaf_restore_clean_samples(
        clean, degraded, labels, torch.ones(4, dtype=torch.bool))
    check(all(torch.equal(a, b) for a, b in zip(all_clean, clean)),
          '전부 true이면 모든 센서가 clean')
    check(torch.all(all_labels['presence'] == 1), '전부 true인 presence')
    for key in ('severity', 'op', 'mask', 'mask16'):
        check(torch.count_nonzero(all_labels[key]) == 0,
              f'전부 true인 {key}')

    check(all(torch.equal(a, b) for a, b in zip(clean, clean_before)),
          '입력 clean 리스트가 제자리 수정됨')
    check(all(torch.equal(a, b) for a, b in zip(degraded, degraded_before)),
          '입력 degraded 리스트가 제자리 수정됨')
    check(all(torch.equal(labels[key], labels_before[key]) for key in labels),
          '입력 labels dict가 제자리 수정됨')

    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    dedicated = torch.Generator(device='cpu').manual_seed(123 + 7919)
    torch.rand(4, generator=dedicated)
    check(torch.equal(torch.rand(1), expected), '전용 Generator가 전역 난수를 소비함')
    print('ALL PASS')


if __name__ == '__main__':
    main()
