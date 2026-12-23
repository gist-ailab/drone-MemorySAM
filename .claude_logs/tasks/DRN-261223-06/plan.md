착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261223-06 · MUSES LiDAR 입력 지도 비교 (LiDAR 단독 학습 세 팔) — 계획

- 등록: 2026-12-23, 세션 "mmsam | manuscript discussion"(method). 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261223-06`.
- 승인: user 직접(이 세션, 2026-12-23 14:37:28 KST) "응 그렇게 해". 물은 내용 = 예전 두 모델의 재평가와 LiDAR 단독 학습 세 개를 등록해 monitoring 에 기동을 요청하고, 4센서 축소 보정 학습(DRN-261223-05)은 그 결과까지 보류한다.
- 근거: `tasks/DRN-261222-02/input_representation_check.md`(입력 실측), 기준선 결과 `tasks/DRN-261222-02/analysis.md`.

## 1. 무엇을 보는가

LiDAR 신호가 모델에 들어가기 전에 약해지고 틀어지는 이유가 넷이다. 축소할 때의 희석(1), 영상과의 위치 어긋남(2), 점이 작아 토큰 안이 비는 것(3), 점을 키울 때 먼 배경이 작은 물체를 덮는 것(4). (1)은 DRN-261222-02 의 L1 에서 고쳤고 LiDAR 단독 점수가 +3.05 올랐다. 이 항목은 (2) · (3) · (4)를 하나씩 고쳐 4센서로 옮길 입력을 정한다.

## 2. 팔과 바꾼 것

| 팔 | 지도 폴더(`DATASET.PROJ_DIR`) | 움직임 보정 | 점 크기 | 겹칠 때 | 바꾼 것 하나 | 비교 대상 |
|---|---|---|---|---|---|---|
| L1(기준선, 끝남) | `projected_to_rgb` | 끔 | 2x2 | 최댓값 | | |
| ① mc2 | `projected_to_rgb_mc2`(새로 만듦) | 켬 | 2x2 | 최댓값 | 움직임 보정 | L1 |
| ② mc7max | `projected_to_rgb_dgf`(예전 P47-1 이 쓴 LiDAR 지도) | 켬 | 7x7 | 최댓값(maxpool 과 같은 연산) | 점 크기 | ① |
| ③ mc7near | `projected_to_rgb_mc7near`(새로 만듦) | 켬 | 7x7 | 가까운 점 우선, 세 채널이 같은 점의 값 | 겹칠 때의 규칙 | ②, 병기 ① |

- 나머지는 L1 과 같다: LiDAR 단독, 동결 DINOv3 ViT-L + LoRA, 768 학습, 40 epoch, 시드 20260902, 단일 패스 열화 학습, 유효 화소 정규화 축소(`SPARSE_RESAMPLE: normalized`).
- config: `configs/levine-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSR_{mc2,mc7max,mc7near}_s2_768.yaml`. L1 의 levine config 와 키 단위로 비교해 `DATASET.PROJ_DIR` 과 `SAVE_DIR` 만 다른 것을 확인했다. 다른 서버로 옮길 때는 `DATASET.ROOT` · `TEST.FILE` · `SAVE_DIR` 접두어만 바꾼다.

## 3. 지도

- 만든 도구: `tools/project_muses_dgfusion.py`, 새 세트 `mc2` · `mc7near`(LiDAR 전용). 확인 스크립트 `tools/smoke_project_muses_lidar.py`.
- 배포본: 아래 log.md 의 경로와 md5. 서버의 MUSES 폴더 아래에 풀면 `projected_to_rgb_mc2/lidar`, `projected_to_rgb_dgf/lidar`, `projected_to_rgb_mc7near/lidar` 가 생긴다. LiDAR 단독 학습이므로 다른 센서 폴더는 필요 없다.
- 지금 쓰는 `projected_to_rgb` 는 건드리지 않는다.

## 4. 기준 (정본은 lab-plan)

- 주 지표: LiDAR 단독 공식 val 250장 mIoU, 평가 1536. 1024 를 함께 적는다. 기준선 L1 = 56.56(1536) · 60.49(1024).
- 비교마다 +2.0 이상이면 그 요소를 채택하고, +0.5 ~ +2.0 이면 두 팔의 둘째 시드를 돌린 뒤 정하고, +0.5 미만이면 채택하지 않는다.
- 4센서로 옮길 입력은 채택된 요소만 합친 것이다. ② 와 ③ 이 0.5 안에서 같으면 비교 대상 DGFusion 과 같은 ② 를 쓴다.
- 기제 확인(판정 보조): 작은 물체 7클래스(pole · traffic light · traffic sign · person · rider · motorcycle · bicycle) 평균 IoU. L1 은 1536 에서 32.64 다. ① > L1 이면 어긋남 설명과 맞고, ③ > ② 이면 덮어쓰기 설명과 맞다.
- 사전 예측(결과 전): ① − L1 = +0.5 ~ +1.5, ② − ① = −0.5 ~ +1.0, ③ − ② = +0.5 ~ +1.5. 확신은 낮다.

## 5. 기동할 때 볼 것

- 로그에 `[SPARSE-RESAMPLE] mode=normalized` 와 `backbone=` 줄이 있고 `falling back` 이 없어야 한다.
- 순서는 ① → ③ → ② 를 권한다. ① 이 ② · ③ 의 기준이고, ② 는 예전 학습에서 쓴 지도라 새로 알게 되는 것이 가장 적다. 빈 GPU 가 여럿이면 함께 돌려도 된다.
- 한 학습은 RTX 3090 한 장에서 1.5 ~ 5.5시간이다(L0 1시간 28분 levine, L1 5시간 29분 bengio 실측).
- 평가: 학습 config 에서 `EVAL.IMAGE_SIZE` 만 바꾼 `--side 1536` · `--side 1024` 두 번, 학습기 val-best(top1) 체크포인트.

```bash
python tools/muses_robust_eval.py --cfg <학습 config> --ckpt <top1> --dataset-root <MUSES> --side 1536 --protocol clean --out <OUT>/clean_1536
python tools/muses_robust_eval.py --cfg <학습 config> --ckpt <top1> --dataset-root <MUSES> --side 1024 --protocol clean --out <OUT>/clean_1024
```

## 6. 한계

- 시드 하나다. LiDAR 단독 모델의 시드 편차를 잰 적이 없어 +2.0 아래의 차이는 둘째 시드 없이 결론 내지 않는다.
- LiDAR 단독에서 좋아져도 4센서에서 좋아진다는 보장은 없다. 예전 P47-1 은 신호를 살린 지도였는데도 4센서 점수가 뚜렷이 오르지 않았다. 그 이유의 일부를 DRN-261223-07(예전 체크포인트 재평가)이 본다.
- 가까운 점 우선은 앞 물체의 값을 최대 3화소 밖으로 번지게 한다. 그 손해는 재지 않았다.

## 정정
