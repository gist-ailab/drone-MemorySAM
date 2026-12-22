착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261222-03 · 04 · MUSES 학습 기하를 DGFusion 과 맞춘 두 런 — (가) 단일 패스 · (나) (가) + 공유 안내 SGA — 계획

- 등록: 2026-12-22, 세션 "mmsam | manuscript discussion"(method). 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261222-03`, `lab-plan show DRN-261222-04`. 이 문서는 두 항목이 같이 쓴다.
- 요청: 세미나 발표자료 질의응답 세션이 user 의 직접 발언을 전했다(method 수신함 `20261222-170603-request-17e51855`): "학습도 더 높게 해야 성능이 더 올라가는거 아니야?", "실험 세팅이 공정해야 한다는거야 내말은", "응 그 설정으로 method 세션에 요청해줘".
- 기동 동의: user 가 이 세션에 직접 "응 amphibious 에서 단일 패스부터 기동 요청해줘"(2026-12-22).

## 1. 무엇을 보는가

- (가) − 단일 패스(82.06) = 학습 입력 기하의 효과. (나) − (가) = 같은 기하에서 구조 안내 어댑터(SGA)의 효과. 주 지표는 센서가 모두 있을 때의 공식 val 1536.

## 2. 근거

- DGFusion · CAFuser 공식 설정(요청 세션이 `configs/muses/Base-MUSES-UnifiedSegmentation.yaml` 로 확인): 짧은 변 1024 × 0.5 ~ 2.0(16단계에서 무작위), 조각 512×1024, 평가 짧은 변 1024. 원본 짧은 변 1080 대비 학습 0.47 ~ 1.90배.
- 우리: 로더가 1080×1920 을 위아래 420 화소씩 채워 1920×1920 정사각을 만들고, 학습 변환이 768 × U(0.5, 2.0) 로 줄여 768² 를 자른다. 원본 대비 0.20 ~ 0.80배다.
- 실측(2026-12-22, MUSES train 12장, 이 세션): 지금 학습 조각에서 라벨 255(채움 포함)가 평균 47.7%(최대 87.5%), native_crop 조각에서는 평균 20.7%(최대 55.5%, 원래 GT 의 무시 영역과 작은 배율에서의 오른쪽 채움). 표본당 로딩 + 변환은 1.13초 대 0.54초(CPU).

## 3. 설정

| | (가) DRN-261222-03 | (나) DRN-261222-04 |
|---|---|---|
| config | `configs/<srv>-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_dgfgeo.yaml` | `..._A2L9sgaSideL_s2_dgfgeo.yaml` |
| 원본 대비 바꾼 것 | DATASET.TRAIN_GEOMETRY native_crop(NATIVE_HW [1080, 1920] · NATIVE_SHORT_SIDES 512 ~ 2048 16단계 · NATIVE_CROP [512, 1024]) | (가) + MODEL.SGA(DRN-261214-03 과 같은 블록) |
| 그대로 둔 것 | 모델, 열화, 손실, 시드 20260902, 40 epoch, 학습 중 val(768), 보조 센서 bilinear 축소, TRAIN.IMAGE_SIZE 768(모델 img_size) | 같음 |

- 구현: `semseg/augmentations_mm.py` 의 `UnpadToNative`(로더의 정사각 채움을 되돌리고, 잘라 내는 영역이 채움인지 확인) · `RandomShortSideResizeCrop`. 가드 대상 로더와 평가 변환은 바꾸지 않았다.

## 4. 평가

- val-best(top1) md5, `tools/eval_muses_official.py` 공식 val 1536 · 1024, 결측 15조합 1536(`tools/muses_robust_eval.py`), 조건 8칸, pole IoU.
- 보조: 마지막 epoch 체크포인트의 공식 val 1536. 학습 중 val(768, 원본 대비 0.40배)이 새 학습 기하 밖이라 val-best 선택이 덜 맞을 수 있어 함께 잰다. 판정은 val-best 로 한다.
- 사전 기준은 lab-plan(정본). (가) ≥ 82.36 진행 · ≤ 82.06 기각, (나) − (가) ≥ +0.30 진행 · ≤ 0.00 기각.
