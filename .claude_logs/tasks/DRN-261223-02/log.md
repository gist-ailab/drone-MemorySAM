# DRN-261223-02 · 03 · 04 — DELIVER 입력 정합 세 판 — 작업 기록

## 2026-12-23 설정 확인 · config 준비 (세션 "mmsam | manuscript discussion", method)

- monitoring 이 전한 user 질문에 답하려고 공식 저장소의 config 상속 사슬 · 기본값 · 데이터 변환 코드를 읽었다. 결과는 `plan.md` 1절.
- config 2개를 만들었다. 기존 config 와 YAML 로 대조해 바뀐 키가 TRAIN_GEOMETRY · NATIVE_HW · NATIVE_SHORT_SIDES · NATIVE_CROP · SAVE_DIR 뿐임을 확인했다(단일 패스의 기준은 시드 821 단일 패스, 서버 경로 · DDP · 쓰이지 않는 교사 경로는 다르다). 코드는 바꾸지 않았다.
- 확인(로컬 CPU):
  - 실제 DELIVER train 3,983장에서 뽑은 300조각: 네 센서와 라벨이 모두 512×1024, 유효 화소 16개 미만 0개, 1/16 격자에서 유효 칸이 없는 조각 0개, 무시 라벨 평균 8.5%(지금 768 조각 80개는 14.1%).
  - 학습 스크립트 전체(`train_reliadino.py`)를 작은 모델(ViT-B, 조각 128×256, 공유 안내 SGA 켬)로 30 step: 가중치 갱신을 포함해 손실에 nan 없음.
  - ViT-L · 512×1024 · GPU · bf16 은 확인하지 않았다. 같은 크기의 MUSES 학습(DRN-261222-03)은 GPU 에서 돌고 있다.
- 등록: DRN-261223-02(idea). SGA 판은 등록부가 DRN-261222-04 와 중복으로 거부해 등록하지 않았다(`--force` 는 user 동의가 있을 때만).
- 소요 시간 정정: 처음에 'RTX 3090 25시간 10분'이라고 적었으나 yeon GPU 두 장으로 잰 값이었다. 한 장 실측은 RTX 5090 14시간 53분(amphibious-demo, 시드 902), RTX 3090 약 31시간(levine, DRN-261128-01)이다. 등록 값과 monitoring 회신을 고쳤다.
- monitoring 이 user 의 직접 답을 받아 queued 로 바꾸고 labq 대기열에 넣었다. bengio · lecun(둘 다 RTX 3090) 중 빈 GPU 에 자동 배치되고, 서버판 config 는 labq 가 경로와 SAVE_DIR 만 바꿔 커밋한다. 첫 epoch 의 손실 확인은 monitoring 이 한다.

## 2026-12-23 입력 정합 판 구현 · 검수 (같은 세션)

- user 추가 지시를 monitoring 이 직접 들었다: "우리 deliver 를 dgfusion 에 맞게 맞춰줘. 배치는 그냥 queue로 채워서 넣어주고", "실행이 바로 되게 하도록 해줘 내가 yes를 누를때까지 대기하지말고". DRN-261223-02 를 정합 판으로 바꾸고(학습 시작 전, 큐에서 뺌), 어댑터 두 판을 DRN-261223-03 · 04 로 등록했다.
- 구현: 코딩 워커 glm(herdr 세션 `glmcode-dgfmatch`)이 `semseg/augmentations_mm.py` 와 `tools/smoke_dgf_match.py` 를 썼고, 이 세션이 줄 단위로 검수해 주석 한 곳을 고쳤다.
- 확인(로컬 CPU):
  - `tools/smoke_dgf_match.py` D1 ~ D6, `smoke_native_geometry.py`, `smoke_sparse_inject.py` 모두 통과. 평가 하네스 가드 OK(가드 대상 8파일 변경 없음).
  - 기존 config(768 기하 · DGFusion 기하 · 정규화 축소)의 학습 · 평가 입력이 이전 코드와 바이트 단위로 같다: 108건 비교, 차이 0건.
  - 실제 DELIVER 표본 8장을 공식 코드의 연산(cv2.dilate → PIL NEAREST → 조각)으로 따로 만들어 비교: 학습 · 평가 48건 가운데 47건 완전 일치, 1건(짧은 변 1945)은 화소 8개만 다르다. 원인은 좌표가 정확히 정수(521.0)에 떨어지는 가운데 한 열에서 PIL 과 torch 의 반올림 방향이 다른 것이다(16개 배율 전체 20,474열 가운데 2열).
  - 유효 화소 비율: LiDAR 10.7% → 22.7%, event 12.6% → 26.0%. LiDAR 평가 입력의 평균 크기는 0.0062 → 0.0130.
  - 학습 스크립트 전체(`train_reliadino.py`)를 작은 모델(ViT-B, 조각 128×256, 값 교환 SGA, 정합 입력)로 돌림: 16 step 동안 손실에 nan 없음. 그 뒤에는 이 컴퓨터의 다른 작업(시뮬레이션) 때문에 느려져 시간 제한으로 끊겼다. 가중치 갱신을 2 step 마다 하도록 바꿔 다시 돌려 갱신 2회를 포함한 4 step 까지 손실이 유한한 것을 확인했다. 기하만 맞춘 공유 안내 판은 앞서 30 step 을 확인했다.
- GPU 에서는 돌려 보지 않았다. 첫 epoch 의 손실과 기동 로그(`[NATIVE-GEOMETRY]`, `[POINT-DILATION] event=3 lidar=3`, `[SPARSE-RESAMPLE] mode=nearest`)는 monitoring 이 확인한다.
