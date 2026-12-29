append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |

## 2026-12-28 21시 ~ 12-30 00시 준비 (analysis)

- 후보 셋을 비교해 D(얕은 블록 토큰을 융합 입력에 더함)를 골랐다. method 와 겹치지 않음을 확인했다(method 는 B, injector 는 양쪽 모두 하지 않음).
- 사전 확인(lecun GPU 3, 233초): 이 방법을 지지하지 않는다. plan.md 3절.
- 구현: 커밋 22d0bb1b(develop 병합 bb7a536f). 워커(codex)는 지시문을 읽지 못하고 멈춰 이 세션이 직접 작성했다. 독립 검수는 받지 않았다.
- 확인한 것: smoke_depth_tokens 15항목, 기존 smoke_sparse_inject · smoke_sparse_splat ALL PASS, 평가 하네스 가드 8개 파일 일치. 실제 가중치(82.87 체크포인트, val 2장, CPU)에서 켠 모델과 기준 모델의 융합 입력 차이 0. 빠진 키는 depth_tokens 36개뿐이다.
- 확인하지 못한 것: 실제 가중치의 최종 로짓 비교. CPU 에서는 기준 모델도 NaN 이 나온다(ISSUE-044).
- 이 세션이 도구 호출 사이에 여러 번 몇 시간씩 멈춰 준비가 하루 이상 늦어졌다. 그동안 lecun 의 빈 자리가 없어졌다.
- 학습 루프 시험(12-30 00시, 이 PC 의 CPU, 학습 16장 · 평가 2장 · 256 crop, 실제 사전학습 백본): 첫 epoch 의 학습 · 평가가 돌았다. `backbone=vit_large_patch16_dinov3` 이고 무작위 초기화로 떨어지지 않았다. 갱신 한 번 뒤 잔차 비율은 LiDAR 0.0114 · event 0.0111 · radar 0.0101 이다. 점수(mIoU 1.03)는 배선 확인용이라 뜻이 없다.
- TODO: GPU 기동 시험(768 crop, RTX 3090 의 메모리와 반복 속도). 12-29 08:40 에 lecun 에서 시도했으나 빈 GPU 가 없었고, 12-30 00:10 에도 7개 서버에 빈 GPU 기준을 만족하는 카드가 없었다. 배치할 때 첫 10분을 기동 시험으로 삼는다.

## 2026-12-30 00:19 학습 시작 (manager 가 배치, analysis 가 로그 확인)

- 서버: hinton GPU 4(RTX 3090 24GB, 12-29 밤에 교체된 카드). lecun 은 빈 카드가 없었다. 커밋 ee047c0c(구현 22d0bb1b 포함), config 는 labq 가 DATASET.ROOT · TEST.FILE · SAVE_DIR 만 바꿔 파생했다.
- 00:23 에 로그에서 확인: `[DEPTH-TOKENS] ... params=1,592,064`, `backbone=vit_large_patch16_dinov3`, `falling back` 없음, 학습 1500장 · 평가 250장, 278/1500 반복(초당 1.20회), 손실 9.39(유한), 메모리 21.3GB. 위의 GPU 기동 시험 TODO 는 이것으로 대신한다.
- CPU 학습 루프 시험은 둘째 epoch 까지 정상 종료했다(exit 0). 잔차 비율은 갱신 한 번 뒤 약 0.011, epoch 2 뒤 0.108 ~ 0.121 이었다. 배선이 살아 있다는 뜻일 뿐 효과의 근거는 아니다.
- 예상 종료 12-30 16시 전후(manager). 끝나면 manager 가 공식 val 정사각 1536 과 잔차를 끈 점수를 재서 보낸다.
