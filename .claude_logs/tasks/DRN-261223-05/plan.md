착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261223-05 · MUSES 4센서 단일 패스에 유효 화소 정규화 축소 적용 — 계획

- 등록: 2026-12-23, 세션 "mmsam | manuscript discussion"(method). 상태 idea(기동은 user 확인 뒤). 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261223-05`.
- 앞 단계: LiDAR 단독 진단 DRN-261222-02 의 L1 − L0 = +3.05(공식 val 1536)가 진행 기준(+2.0)을 넘었다. 이 런은 그 plan.md 8절에 미리 적어 둔 다음 단계다.

## 1. 무엇을 보는가

희소 센서 지도(LiDAR · event · radar)를 줄일 때 값이 빈 화소와 평균되어 희석된다. 값이 있는 화소끼리만 평균하도록 고치면, 센서가 모두 있을 때의 점수(목표 1순위)도 오르는가.

## 2. 바꾼 것 하나

- config `configs/amphibious-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9singlepassSR_s2_768.yaml` = 단일 패스 s2(DRN-261128-03) + `DATASET.SPARSE_RESAMPLE: normalized` · `SPARSE_KEYS: [lidar, event, radar]`. 다른 키는 SAVE_DIR 뿐이다(두 config 를 키 단위로 비교해 확인).
- 학습과 평가 변환에 모두 적용된다. 평가 config 는 반드시 이 학습 config 에서 `EVAL.IMAGE_SIZE` 만 바꿔 만든다.

## 3. 확인한 것 (CPU, 실제 MUSES val 4장, 평가 1536)

| 센서 | 지금: 첫 채널 값 ÷ 유효 점 평균 | 이 config |
|---|---|---|
| LiDAR | 0.417 | 1.000 |
| event | 0.796 | 1.000 |
| radar | 1.000 | 1.000 |

- 학습 변환(실제 train 4장, 기준 config 와 같은 난수): RGB 와 라벨은 바이트 단위로 같고, 센서 지도의 평균 크기는 LiDAR 2.81 ~ 3.92배 · event 1.60 ~ 2.12배 · radar 1.18 ~ 1.31배가 된다.
- 따라서 변화가 큰 것은 LiDAR 와 event 다. radar 는 평가 1536 에서는 그대로이고, 더 작게 줄이는 학습 배율에서만 조금 바뀐다.
- 기동 로그에 `[SPARSE-RESAMPLE] mode=normalized keys=['event', 'lidar', 'radar']` 가 있어야 한다.

## 4. 기대와 위험

- 기대 폭은 작다(+0.3 ~ +0.5). 4센서에서 LiDAR 를 더한 총 이득이 +0.74 이기 때문이다.
- 희석된 값에는 점의 밀도가 섞여 있었다. 정규화하면 밀도 정보가 값에서 빠진다. 밀도가 유용한 단서였다면 손해가 날 수 있다.
- LiDAR 단독 진단에서 안개 밤이 1536 에서 −3.26, 1024 에서 +1.12 로 부호가 갈렸다. 4센서에서 LiDAR 의 몫이 가장 큰 칸이 안개 밤이라 보조 지표로 따로 본다.

## 5. 기준 (정본은 lab-plan)

- 센서 모두의 공식 val 1536 ≥ 82.36 진행(시드 추가), ≤ 82.06 기각, 사이는 보류(둘째 시드).

## 6. 통과하면

- 비교 공정성: 같은 수정을 어댑터 판(값 교환 SGA)의 기준선에도 적용해야 한다. 이 수정은 데이터셋 저자의 관행(값을 지키는 nearest 축소, MUSES 논문 부록 F.1)과 같은 방향이라 방법의 새로움으로 쓰지 않는다.
