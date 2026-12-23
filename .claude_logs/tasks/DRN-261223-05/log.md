# DRN-261223-05 · MUSES 4센서 단일 패스 + 유효 화소 정규화 축소 — 작업 기록

## 2026-12-23 등록 (세션 "mmsam | manuscript discussion", method)

- 중복 확인: `lab-plan check` "normalized 4센서" · "유효 화소 정규화" · "SPARSE_RESAMPLE" · "singlepassSR". 겹치는 항목은 앞 단계인 DRN-261222-02 뿐이다.
- config 를 만들고 기준 config 와 키 단위로 비교했다(SPARSE_RESAMPLE · SPARSE_KEYS · SAVE_DIR 만 다름). 저장소 변환으로 세 센서의 값이 1.000배로 지켜지는 것을 실제 영상 4장에서 확인했다.
- 상태는 idea 다. 기동은 user 확인 뒤 manager 가 한다.
- 12:30 학습 변환 확인: 기준 config 와 같은 난수로 실제 train 4장을 비교해 RGB · 라벨은 같고 희소 센서만 다름을 확인했다(CPU, 모델 없음). 4센서 모델과 함께 GPU 에서 돌려 보지는 않았다. 같은 축소 규칙은 LiDAR 단독 학습 40 epoch(DRN-261222-02 L1)에서 이미 돌았다.
- user 에게 이 세션에서 직접 물었다(12:27): 이 런을 큐에 넣을지, DELIVER 어댑터 두 판(DRN-261223-03 · 04)을 단일 패스 결과 뒤로 미룰지. 답을 기다린다.

- 2026-12-23 14시대: 입력 표현 점검(`tasks/DRN-261222-02/input_representation_check.md`) 뒤, 이 런을 먼저 돌리자는 권고를 바꿨다. LiDAR 단독으로 움직임 보정과 점 확대 방식을 먼저 비교해 입력을 정하고, 그 입력으로 4센서를 돌리는 순서를 user 에게 제안했다. 상태는 idea 그대로다.
