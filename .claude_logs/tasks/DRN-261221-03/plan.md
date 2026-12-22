착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261221-03 · 여지 확인: MUSES 에서 RGB 없이 LiDAR · event · radar 로만 학습한 전용 모델 — 계획

- id: DRN-261221-03 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-21, 세션 "mmsam | manuscript discussion"(method). 상태 idea(기동은 user 확인 뒤).
- user 지시(2026-12-21): 이 세션에 직접 "해야할게 생겼어 sga 관련 모델 분석결과를 통한 추가구조안이야". analysis 세션에 직접(inbox method `20261221-133126-request-91f04bd7` 로 전달) "를 하게 해야하잖아 분석결과를 method 세션에게 보내볼래?"("를" = "한 센서가 망가지면 그 센서의 보정 세기를 내리고 다른 센서를 올린다").
- 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261221-03`. 왜 필요한지는 `.claude_logs/decisions/2026-12-21-sga-reliability-supervised-exchange-proposal.md` 3절 · 6절 0-b.

## 1. 무엇을 보는 실험인가

구조 안내 어댑터 일곱 판의 RGB 없는 7조합 평균은 45.36 ~ 46.65 안에 있다. 이 값이 남은 센서(LiDAR · event · radar)의 한계인지, 4센서 한 모델이라서 덜 나오는 것인지를 잰 적이 없다.
RGB 없이 세 센서로만 학습한 전용 모델을 같은 레시피 · 같은 시드로 하나 만들어, 한 모델의 RGB 결측 평가와 비교한다. DELIVER 에서는 한 모델이 전용 모델과 같거나 높았다(DRN-261208-01: RGB 단독 test −0.04, RGB + depth +1.48).

| 4센서 단일 패스 s2 에 남긴 센서(평가 1536) | 공식 val |
|---|---|
| LiDAR + event + radar | 58.20 |
| LiDAR + event | 56.34 |
| LiDAR + radar | 49.45 |
| event + radar | 44.61 |
| LiDAR | 48.91 |
| event | 42.41 |
| radar | 17.64 |
| 7조합 평균 | 45.36 |

원본: NAS `analysis_logs/muses_sp_s2_robust_20261129/emm/summary.csv`.

## 2. 설정

- 바꾼 변수: `DATASET.MODALS` 를 `['lidar', 'event', 'radar']` 로 하나만 바꾼다(RGB 제거). 레시피(단일 패스, 손상 확률 0.5, 통째 결측 비율 0.2) · 시드 20260902 · 40 epoch · 768 크롭은 같다. 어댑터는 없다.
- config: `configs/amphibious-muses_elr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_768.yaml`(md5 6c03447fde0d9edd61193dc728d5f1d1). 경로는 amphibious-demo 기준이다.
- MUSES 로더는 센서 목록에 RGB 가 없어도 돈다(RGB 는 크기 기준으로만 읽고 출력에서 빠진다, `semseg/datasets/muses.py:247-281`).

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

- 전용 모델을 공식 val(평가 1536)과 자기 7조합(센서를 0 으로 채우는 같은 도구, 평가 1536)으로 잰다.
- 7조합 평균의 차(전용 − 한 모델의 45.36)가 +1.0 미만이면 "RGB 결측에서 한 모델은 이미 전용 수준이고 이 축에 올릴 여지가 없다".
- +1.0 이상 +2.0 미만이면 "여지가 작다". +2.0 이상이면 "여지가 있다"(구조 팔의 진행 기준 +2.0 과 같은 크기)이고, 가설("한 모델이 이미 전용 수준")은 MUSES 의 RGB 결측에서 성립하지 않는다.
- 1시드. 경계에 걸리면 둘째 시드를 돌린다.

## 4. 배치 · 평가 (manager)

- GPU 1장, 학습 약 5시간(추정) + 평가 약 1.5시간. 도는 작업을 멈추지 않는다.
- 기동 직후 확인: `Found … train` 줄, 센서 3개로 모델이 만들어졌는지(`total_trainable=66,689,334`), `backbone=vit_large_patch16_dinov3`, iteration 전진.
- 평가: 공식 val 1024 · 1536, 결측 7조합(1536, 조합별 표). test 제출은 하지 않는다(4센서 모델이 아니다).

## 5. 읽을 때 주의

- 전용 모델은 상한이 아니라 기준이다. 한 모델은 RGB 와 함께 학습하며 얻은 것을 다른 센서 흐름으로 넘겨받아 전용 모델을 넘을 수 있다(DELIVER 의 RGB + depth +1.48).
- 결과가 "여지 없음"이면 구조 팔의 기각을 설명하는 근거가 되고, "여지 있음"이면 구조 팔이 못 올린 까닭을 따로 찾아야 한다.

## 정정
