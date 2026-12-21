append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-21 | 등록 · 설정(세션 "mmsam \| manuscript discussion", method) | `configs/amphibious-muses_elr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_768.yaml` | 아래 2026-12-21 절 |

## 2026-12-21 등록과 설정

- config 는 단일 패스 MUSES s2 config 에서 `DATASET.MODALS` 와 `SAVE_DIR` 만 다르다(yaml 로드로 대조).
- MUSES 로더는 센서 목록에 RGB 가 없어도 돈다: RGB 는 크기 기준과 변환용으로 읽고 출력 목록에서 빠진다(`semseg/datasets/muses.py:247-281`, 코드 확인. 실제 데이터로 돌려 보지는 않았다).
- 기동 확인값(허브 CPU 에서 이 config 로 MUSES ViT-L 모델을 만들어 확인): 센서 3개(lidar, event, radar)로 모델이 만들어진다. `[E-LORA] mode=per_modal lora_trainable=2,359,296 total_trainable=66,689,334`. 학습 forward + backward 한 번에 손실이 유한하다.
- GPU 실행과 실제 데이터 로딩은 확인하지 못했다.

