착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261223-02 · 03 · 04 — DELIVER 입력 처리를 DGFusion 과 맞춘 세 판 — 계획

- 세 판: 단일 패스 = DRN-261223-02, 공유 안내 SGA = DRN-261223-03, 값 교환 SGA = DRN-261223-04. 이 문서를 함께 쓴다. 가설 · 기준의 정본은 `lab-plan show <id>`.
- 등록: 2026-12-23, 세션 "mmsam | manuscript discussion"(method). 처음에는 학습 기하만 맞춘 판으로 등록했고, 학습을 시작하기 전에 센서 입력 처리까지 맞춘 판으로 바꿨다.
- user 지시(monitoring 세션이 직접 들음): "우리 deliver 를 dgfusion 에 맞게 맞춰줘. 배치는 그냥 queue로 채워서 넣어주고", "실행이 바로 되게 하도록 해줘 내가 yes를 누를때까지 대기하지말고".

## 1. DGFusion 의 DELIVER 학습 설정과 맞추는 범위

출처(직접 읽음): `timbroed/DGFusion` master cc7f1232(2026-01-26). `configs/deliver/swin/dgfusion_swin_tiny_bs8_200k_deliver_clde.yaml` → `oneformer_R50_bs8_90k_deliver.yaml` → `Base-DeLiVER-UnifiedSegmentation.yaml`. 입력 크기 키는 맨 아래 Base 에만 있고 위에서 덮어쓰지 않는다. CAFuser 의 Base 파일과 내용이 같다. 기본값은 `cafuser/config.py`, 변환은 `deliver_semantic_dataset_mapper.py`.

| 항목 | DGFusion | 지금까지의 우리 DELIVER | 이번 정합 판 |
|---|---|---|---|
| 짧은 변(MIN_SIZE_TRAIN) | 512, 614, …, 2048 의 16단계에서 무작위 | 768 × U(0.5, 2.0) = 384 ~ 1536 | **맞춤** |
| 원본 1042² 대비 배율 | 0.49 ~ 1.97배(평균 1.23) | 0.37 ~ 1.47배(평균 0.92) | **맞춤** |
| 조각(CROP) | 512×1024(세로×가로), absolute, 한 클래스 면적 제한 없음(1.0) | 768×768 | **맞춤** |
| 카메라가 아닌 센서의 크기 조정 | nearest(학습 · 평가 모두) | bilinear | **맞춤** |
| 점 확장(dilation) | 원본 해상도에서 LiDAR 3×3 · event 3×3(학습 · 평가 모두, 기본값 그대로). CAFuser-CAA 는 LiDAR 만 2×2 | 없음 | **맞춤**(LiDAR 3×3 · event 3×3) |
| 색 증강 · 뒤집기 | SSD 색 증강, 좌우 뒤집기 | 같음(DGFUSION_AUG) | 같음 |
| 센서 무작위 제거(RANDOM_DROP) | 0(끔) | 끔 | 같음 |
| 평가 크기 | 1042² → 1024²(CMNEXT_EQUIVALENT_EVAL 기본 켜짐) | 1024² | 같음 |
| 채점 정답의 크기 | 1024² 로 줄인 정답 | 원본 1042² 정답(legal v2) | 남김 |
| 배치 · 반복 | 8장 · 200,000회 = 160만 장(3,983장이면 약 402 epoch) | 유효 16장 · 9,920회 = 15.9만 장(40 epoch) | 남김 |
| 정규화 | 센서마다 데이터셋 평균 · 표준편차 | RGB 만 ImageNet, 나머지 ÷255 | 남김 |
| 최적화(학습률 1e-4, 백본 0.1배, warmup 없음) | 백본까지 학습 | 백본 동결 + LoRA | 남김 |
| 점 확장 뒤 채널 순서 | 넓힌 센서만 RGB ↔ BGR 이 뒤바뀜(코드의 부수 효과) | 원래 순서 | 남김 |

남긴 이유
- **배치 · 반복**: 학습 장수를 맞추면 지금의 10배라 RTX 3090 한 장으로 약 13일이 걸린다. 우리 쪽이 훨씬 적게 보고 배우는 조건이므로, 남겨 두어도 비교가 우리에게 유리해지지 않는다. 유효 배치 16 은 우리 모든 런의 공통 조건이라 바꾸면 기존 결과와 비교할 수 없다.
- **정규화**: 채널마다 값을 옮기고 늘리는 연산이라 담긴 정보는 같다. DGFusion 은 백본까지 학습하므로 어떤 범위든 적응하지만, 우리는 동결 DINOv3 를 쓴다. DGFusion 의 LiDAR 통계(평균 1.80, 표준편차 7.79)를 그대로 쓰면 입력이 최대 32 까지 커져 사전 학습 때의 범위(약 −2.1 ~ 2.6)를 크게 벗어난다.
- **최적화**: 모델 구조에 딸린 설정이다. 백본을 학습하지 않으므로 맞출 대상이 없다.
- **채점 정답의 크기**: 우리 하네스는 가드 대상이고 기존 모든 수치가 이 방식이다. DGFusion 논문 값과의 비교 조건은 이번에 바뀌지 않는다.

- 논문 본문은 배치 8 과 200k 반복만 적고 조각 크기는 적지 않는다(arXiv 2509.09828, III-C). 크기는 config 가 유일한 출처다.
- 두 저장소의 configs 에는 deliver 와 muses 만 있다. MCubeS 에는 공식 설정이 없다.

## 2. 무엇을 보는가, 얼마나 기대하는가

- 첫 질문(02): 입력 처리를 DGFusion 과 맞추면 우리 단일 패스의 DELIVER test 가 달라지는가. 기준은 같은 시드의 지금 단일 패스 59.56.
- 둘째 질문(03 · 04): 맞춘 조건에서 구조 안내 어댑터가 단일 패스(02)를 넘는가. MUSES 의 DRN-261222-04 · DRN-261223-01 과 짝이 되는 런이다.
- 세 가지(기하, nearest, 점 확장)를 한꺼번에 바꾸므로, 02 에서 차이가 나도 어느 것 때문인지는 이 런만으로 알 수 없다. ±1.0 이상 차이가 나면 기하만 맞춘 판(`…singlepass_dgfgeo_1gpu.yaml`)을 돌려 나눈다.
- 기대는 크지 않다. 학습 배율은 두 설정이 대부분 겹친다. 3×3 확장은 LiDAR 유효 화소를 10.7% → 22.7%, event 를 12.6% → 26.0% 로 늘리지만(실측, 8장), 지금 모델에서 LiDAR 를 빼도 test 가 0.39, event 를 빼도 0.10 만 내려간다(DRN-261128-01).
- 참고: 배율을 더 올린 DRN-261012-01(원본 대비 0.74 ~ 2.2배, 768² 조각)은 같은 평가 해상도 비교에서 test −1.24 로 기각됐고, 넓은 문맥이 필요한 클래스(RailTrack −10.3, Wall −5.4)가 빠졌다.

## 3. config

- `configs/levine-deliver_rgbdel_P46_c3only_seed20260821_screen40_A2L9{singlepass,sgaSideL,sgaPerCXL}_dgfmatch_1gpu.yaml`. 다른 서버 판은 DATASET.ROOT · TEST.FILE · SAVE_DIR 만 바꿔 파생한다.
- 새 키: `DATASET.SPARSE_RESAMPLE: nearest`, `SPARSE_KEYS: [depth, event, lidar]`, `POINT_DILATION: {lidar: 3, event: 3}`. 평가 변환에도 적용되므로 **평가 config 는 반드시 학습 config 에서 파생**한다(EVAL.IMAGE_SIZE 만 1024). 이 키가 빠진 config 로 채점하면 점이 넓혀지지 않은 입력이 들어간다. 로그에 `[POINT-DILATION] event=3 lidar=3` 과 `[SPARSE-RESAMPLE] mode=nearest` 가 있는지 확인한다.
- DELIVER 공개 벤치 키트는 자체 입력 경로를 쓰므로 점 확장이 적용되는지 따로 확인해야 한다.
- 짧은 변이 1024 보다 작으면 오른쪽을 0(라벨 255)으로 채워 512×1024 를 만든다. DGFusion 은 배치를 묶을 때 채운다.
- 필요 메모리: 24GB 급. 같은 어댑터 계열이 768² 조각 · 배치 1 에서 약 19 ~ 20GB 를 썼고 새 조각은 화소 수가 0.89배다(이 조합 자체는 GPU 에서 돌려 보지 않았다).
