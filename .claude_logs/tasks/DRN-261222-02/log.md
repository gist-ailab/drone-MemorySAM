# DRN-261222-02 · 희소 센서 입력 진단(LiDAR 단독 세 팔) — 작업 기록

## 2026-12-22 요청 수신과 GPU 전 측정 (세션 "mmsam | manuscript discussion", method)

- 요청: 세미나 발표자료 질의응답 세션이 user 의 직접 발언을 전했다(method 수신함 `20261222-144646-request-cfcf9ecb`, 이 세션이 claim). 요청 다섯 가지 = 선행 연구 조사, 기존 기록과의 중복 확인, LiDAR 단독 비교 실험 설계(중단 기준 포함), 주 기준을 정상 입력 점수로 둔 설계 검토, 예상 GPU 시간과 함께 user 에게 기동 동의 받기. 동의 범위는 조사와 설계까지다.
- 같은 세션의 다른 전달(수신함 `20261222-144056-request-69ab3aa6`): 목표 1순위 = 센서가 모두 있을 때의 SOTA, EMM · RMM 은 2순위, RGB 없는 조합은 주 목표가 아니다. 여지 확인 DRN-261221-03 은 user 가 그 세션에 직접 승인해 DELIVER 공개 벤치 키트 앞으로 옮겨졌다. 이 세션은 drone-demo 판 config 를 파생해 develop 에 올렸다(024dc39, `configs/dronedemo-muses_elr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_768.yaml`, md5 1bb3b2c45ebd76551b798c03f6dda225, amphibious 판 대비 DATASET.ROOT · TEST.FILE · SAVE_DIR 만 다름).
- GPU 전 측정(모델 없음, 로컬 CPU, MUSES 공식 val 8칸 × 3장). 결과는 `plan.md` 2절.
  - 지금의 bilinear(antialias) 축소가 LiDAR 거리 값을 같은 자리 유효 점 평균의 중앙값 0.255배(768) · 0.260배(1024) · 0.417배(1536)로 희석한다. 유효 화소 정규화 축소는 1.000배, ±10% 안 99.5% 이상.
  - 동결 patch embedding 에 들어가는 입력의 평균 절댓값: RGB 1.18, radar 0.09, LiDAR 0.012, event 0.007.
  - 합성 확인(무작위 6.4% 점, 값 0.5, 1920 → 768): antialias 켜짐 값 중앙값 0.034 · 값이 있는 화소 81%, 꺼짐 0.094 · 23%.
  - 학습 변환 가운데 센서 지도를 보간하는 것은 `RandomResizedCrop` 하나이고(가우시안 흐림은 RGB 에만), 평가는 `Resize` 하나다.
  - 평가 도구 다섯 개가 모두 `get_val_augmentation(..., dataset_cfg=...)` 로 변환을 만든다. `augmentations_mm.py` 는 평가 하네스 가드 대상이 아니다.
- 중복 확인: `lab-plan check` 여덟 질의. 겹치는 항목은 P47-1 밀도화(DRN-260926-109 · 285), A2 고해상 경로(DRN-261012-02, injector 없음), 구조 안내 어댑터 V 팔(미기동)이다. 비교는 `plan.md` 3절.
- 등록: 새 문제 PRB-DRN-261222-01, 항목 DRN-261222-02(idea). DRN-261221-03 의 configs 에 drone-demo 판을 추가(`lab-plan edit`).
- 조사: 첫 조사 에이전트가 Fable 사용 한도로 중단됐다. Opus 로 다시 맡겨 받았다(`survey_prior_work.md`). 요지: 전용 인코더를 ViT 에 주입하는 형태는 MM SAM-adapter(2509.10408) · UniRGB-IR 에 이미 있고, 남는 후보는 희소 인식 토큰화 · radar 포함 희소 센서 셋의 동시 주입 · 축소 오염의 교정이다. 이 세션은 MUSES 논문(2401.12761v4) 부록 F.1 의 "nearest 보간으로 값 보존" · "점 dilation" 서술을 원문으로 다시 확인했다(paper2md 변환본 1190 ~ 1196행). 설계에 미친 영향은 `plan.md` 4-1 절.
- 원자료: 스크립트와 로그를 NAS `analysis_logs/muses_sparse_input_resample_20261222/` 에 둔다.
