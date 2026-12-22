착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261223-02 · DELIVER 단일 패스를 DGFusion 과 같은 학습 기하로 — 계획

- 등록: 2026-12-23, 세션 "mmsam | manuscript discussion"(method), 상태 idea. 가설 · 기준의 정본은 `lab-plan show DRN-261223-02`.
- 요청: user 질문을 monitoring 세션이 전했다. "deliver 데이터셋을 dgfusion 에서는 어떤 config로 학습했는지 알아야겠어 그래야 deliver 도 같은 세팅으로 학습할 수 있잖아". 기동은 user 에게 직접 확인한다.

## 1. DGFusion 의 DELIVER 학습 설정 (공식 저장소에서 직접 확인)

출처: `timbroed/DGFusion` master cc7f1232(2026-01-26). `configs/deliver/swin/dgfusion_swin_tiny_bs8_200k_deliver_clde.yaml` → `oneformer_R50_bs8_90k_deliver.yaml` → `Base-DeLiVER-UnifiedSegmentation.yaml`. 입력 크기 키는 맨 아래 Base 에만 있고 위에서 덮어쓰지 않는다. CAFuser 의 Base 파일과 내용이 같다. 기본값은 `cafuser/config.py`, 변환은 `deliver_semantic_dataset_mapper.py`.

| 항목 | DGFusion · CAFuser | 우리 DELIVER |
|---|---|---|
| 짧은 변(MIN_SIZE_TRAIN) | 512, 614, …, 2048 의 16단계에서 무작위 | 768 × U(0.5, 2.0) = 384 ~ 1536 |
| 원본 1042² 대비 배율 | 0.49 ~ 1.97배(평균 1.23) | 0.37 ~ 1.47배(평균 0.92) |
| 긴 변 상한(MAX_SIZE_TRAIN) | 4096(정사각이라 걸리지 않음) | 없음 |
| 조각(CROP) | 512×1024(세로×가로), absolute. 한 클래스 면적 제한 없음(1.0) | 768×768 |
| SIZE_DIVISIBILITY | −1(변환에서 채우지 않음), 모델에서 32 | 해당 없음 |
| 배치 · 반복 | 8 · 200,000(3,983장이면 약 402 epoch) | 유효 16 · 40 epoch |
| 색 증강 · 뒤집기 | SSD 색 증강, 좌우 뒤집기 | 같음(DGFUSION_AUG) |
| 카메라 / 다른 센서의 크기 조정 | bilinear / nearest | 모두 bilinear |
| 점 확장(dilation) | LiDAR 3×3, event 3×3 | 없음 |
| 정규화 | 센서마다 데이터셋 평균 · 표준편차 | RGB 만 ImageNet, 나머지 ÷255 |
| 평가 | 1042² → 1024²(CMNEXT_EQUIVALENT_EVAL 기본 켜짐) | 1024² |

- 논문 본문은 배치 8 과 200k 반복만 적고 조각 크기는 적지 않는다(arXiv 2509.09828, III-C). 크기는 config 가 유일한 출처다.
- 두 저장소의 configs 에는 deliver 와 muses 만 있다. MCubeS 에는 공식 설정이 없다.

## 2. 무엇을 보는가, 얼마나 기대하는가

- 바꾸는 것은 학습 기하(배율과 조각) 하나다. 크기 조정 방식 · 점 확장 · 정규화 · 학습 길이는 그대로 둔다.
- 기대는 크지 않다. MUSES 는 원본 대비 0.20 ~ 0.80배로만 학습해 DGFusion(0.47 ~ 1.90배)과 크게 달랐지만, DELIVER 는 두 설정이 대부분 겹친다.
- 배율을 더 올린 DRN-261012-01(0.74 ~ 2.2배, 768² 조각)은 같은 평가 해상도 비교에서 test −1.24 로 기각됐고, 넓은 문맥이 필요한 클래스(RailTrack −10.3, Wall −5.4)가 빠졌다.

## 3. config

- `configs/levine-deliver_rgbdel_P46_c3only_seed20260821_screen40_A2L9singlepass_dgfgeo_1gpu.yaml`. 다른 서버 판은 DATASET.ROOT · TEST.FILE · SAVE_DIR 만 바꿔 파생한다.
- 짝이 되는 공유 안내 SGA 판(`…A2L9sgaSideL_dgfgeo_1gpu.yaml`)도 만들어 두었으나 등록하지 않았다. 등록부가 DRN-261222-04 와 겹친다고 거부했고, 단일 패스 결과를 본 뒤 정하는 것이 맞다.
- 짧은 변이 1024 보다 작으면 오른쪽을 0(라벨 255)으로 채워 512×1024 를 만든다. DGFusion 은 배치를 묶을 때 채운다.
