착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261215-02 · 구조 안내 어댑터(SGA)를 보조 센서 흐름에만 거는 판(RGB 흐름 제외), MUSES 4센서 ViT-L s2 — 계획

- id: DRN-261215-02 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-15, 세션 "mmsam | manuscript discussion". user 직접 지시(12-15): "작업예정사항이 있어 muses 에서 우리 sga가 dgfusion을 못 넘었어", "rgb 빼는 실험 등록하고 monitoring에 보내줘, 기존꺼 끄고 넣지는말고 추가해서 넣어줘".
- 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261215-02`. 판정은 method 세션 또는 user 가 한다.
- 검토와 근거: inbox note 20261215-154342-note-7e7432d4(가설 검토와 대안), 20261215-162943-note-9f2a67f0(확인값 반영, 런 권고).

## 1. 무엇을 보는 실험인가

MUSES 4센서 ViT-L s2 에서 모든 센서에 어댑터를 건 S 팔(DRN-261214-03)은 같은 시드 단일 패스보다 센서가 모두 있을 때 낮다. 이 손실이 RGB 흐름에 건 어댑터에서 오는지 본다.

| 같은 시드 s2 | 공식 val | 결측 15조합 | 공식 test |
|---|---|---|---|
| 단일 패스(어댑터 없음) | 82.06 | 64.67 | 80.201 |
| 전 센서 S(DRN-261214-03) | 81.33 | 66.39 | 79.381 |
| DGFusion(발표값) | | | 79.5 |

근거가 된 확인값(manager 보고, 2026-12-15. 공식 val 250장):
- RGB 가 있는 8조합은 전부 −0.29 ~ −0.71, RGB 가 없는 7조합은 평균 +4.28.
- 다른 센서를 모두 끄고 RGB 만 남긴 조합에서 이미 −0.47(전 센서 손실 −0.71 의 약 2/3).
- 융합의 센서별 혼합 스칼라와 router 의 α 는 두 모델에서 거의 같다(차이 0.016 이하).
- 어댑터의 지점별 배율(센서 공유)은 0.70 / 0.91 / 1.22 / 1.47 로 깊을수록 크다.
- test 조건별: 낮 −2.05, 밤 +0.53.

## 2. 설정

- 바꾼 변수 하나: `MODEL.SGA.APPLY_MODALS: ['lidar', 'event', 'radar']`(전 센서 → RGB 제외). 구조 특징 S 는 전 센서 stem 그대로다.
- 그 밖(GUIDE side · PASS offsets · PLACEMENT inblock · DIM 32 · STRUCT_DIM 128 · 시드 20260902 · 40 epoch · 768 크롭 · 배치 1)은 DRN-261214-03 과 같다. 부수 = SAVE_DIR.
- config: `configs/b200-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaAuxL_s2_768.yaml`. 전 센서판(`…A2L9sgaSideL_s2_768.yaml`)과 yaml 차이는 `MODEL.SGA.APPLY_MODALS` 와 `SAVE_DIR` 뿐이다(파생 스크립트가 확인). 경로는 B200 기준이므로 배치할 서버에 맞게 경로 키만 바꿔 파생한다.
- 코드: 커밋 6822ce9(`MODEL.SGA.APPLY_MODALS` 옵션). 옵션을 쓰지 않는 설정은 변경 전 코드와 state_dict 가 값까지 같다.

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

- 예상: RGB 단독에서도 남던 몫(약 −0.47)만 돌아오면 공식 val 은 81.8 근처다. 보조 센서가 함께 있을 때 생기는 몫(약 −0.2)은 이 변경으로 돌아오지 않는다.
- 진행(셋 다): 공식 val ≥ 81.75, 결측 15조합 ≥ 65.9, RGB 없는 7조합의 평균 이득(단일 패스 대비) ≥ +3.0. 넘으면 test 제출을 user 에게 올린다(4센서, 제출은 user). 논문 표에 쓰려면 공식 test 가 DGFusion 79.5 를 넘어야 한다.
- 기각: 공식 val ≤ 81.5(전 센서 S 대비 회복이 +0.2 미만). 원인은 RGB 흐름에 건 어댑터가 아니다.
- 보류: 공식 val 81.5 초과 81.75 미만. 둘째 시드가 필요하다.
- 기제 확인: RGB 만 남긴 조합이 단일 패스 대비 −0.15 이내로 돌아오는지 함께 적는다(전 센서 S 는 −0.47).
- 결측 15조합이 65.0 아래면 RGB 흐름의 어댑터가 결측 이득에 필요했다는 뜻으로 함께 기록한다.
- 채택 조건: 진행 기준을 넘더라도, 같은 규칙(RGB 제외)을 DELIVER ViT-L s821 에 적용해 전 센서 S(test 59.89 · val 70.52)보다 0.5 넘게 내려가지 않음을 확인한 뒤에만 논문 구조로 삼는다. 세 벤치가 한 구조여야 하기 때문이다.
- 표본: 1시드. 공식 val 의 시드 간 표준편차는 과거 3시드에서 0.14 였다.

## 4. 배치 (manager)

- user 지시: 도는 작업을 멈추지 않고 추가로 올린다("기존꺼 끄고 넣지는말고 추가해서 넣어줘").
- GPU 1장, 768 크롭 배치 1(24GB 카드에서 약 12GB). 어느 서버에 얹을지는 manager 가 메모리와 속도를 보고 정한다.
- 기동 확인값(허브 CPU 에서 실제 설정으로 모델을 만들어 확인): `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=1,102,816 apply=lidar,event,radar`, `total_trainable=75,065,661`. 전 센서판은 `params=1,377,632 apply=img,lidar,event,radar`, `total_trainable=75,340,477`.
- `backbone=vit_large_patch16_dinov3`, `falling back` 없음, iteration 전진, 첫 val 통과.
- S 는 `torchvision.ops.deform_conv2d` 를 GPU 에서 쓴다(torchvision 의 CUDA 연산 포함 여부 확인).

## 5. 평가

- 전 센서 S(DRN-261214-03)와 같은 묶음: 공식 val, 결측 15조합(조합별 표 보존), test 제출 zip(radar 포함 4센서, 제출은 user).
- 단일 패스 · 전 센서 S 와 비교할 때 평가 해상도를 같게 한다.
- 평가 config 는 학습 config 에서 파생해 `MODEL.SGA` 블록(`APPLY_MODALS` 포함)을 그대로 둔다. 로그의 `missing=0 unexpected=0` 을 확인한다.
- 학습 없이 할 수 있는 보조 진단(GPU 가 잠깐 날 때): 전 센서 S 체크포인트에 `tools/module_ablation.py --toggles sga_off,sga_off_img,sga_off_aux,sga_off_lidar,sga_off_event,sga_off_radar`(val, day · night).

## 6. 읽을 때 주의

- RGB 단독 조합의 손실이 "RGB 흐름의 어댑터"가 아니라 "보조 흐름이 좋아지면서 공유 헤드가 치른 값"일 수도 있다. 이 실험이 그 둘을 가른다(RGB 에서 빼도 손실이 남으면 후자다).
- DELIVER 에서는 같은 구조가 RGB 에 걸려 있는데 정상 입력이 깎이지 않았다(ViT-B 두 시드 val +1.74 · test +0.66, ViT-L s821 test +0.33). MUSES 에만 있는 요인이 끼어 있다.
- GPU 에서의 실행은 확인하지 못했다(CPU 스모크 14항목, 모델 생성, 학습 모드 한 step, DELIVER ViT-B 설정의 CPU 학습 루프 13 step 만 확인).

## 정정

- 2026-12-15 (같은 날, 기동 전): 4절의 메모리 값이 틀렸다. "24GB 카드에서 약 12GB"는 옛 설정 주석에서 옮긴 값이고, 실제로는 약 20GB 를 쓴다. manager 가 16:52 에 drone-demo(RTX 5090 32GB)에서 15.4GB 를 쓰는 평가 옆에 올렸다가 학습 쪽이 첫 iteration 에서 OOM 으로 끝났다(평가는 계속 진행됐다, manager 보고). 이 런은 다른 작업과 같은 GPU 에 함께 올릴 수 없다. user 지시("기존꺼 끄고 넣지는말고")에 따라 도는 작업은 멈추지 않고, drone-demo 의 DELIVER 평가가 끝난 뒤 순차로 시작한다(그 뒤가 DRN-261215-01). 서버용 설정은 `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaAuxL_s2_768.yaml`(manager 파생, d10ef68)이다. 기동 때의 설정 확인값은 4절의 값과 같았다(`params=1,102,816 apply=lidar,event,radar`, `total_trainable=75,065,661`).
- 2026-12-15 (기동 뒤): 위 정정의 "15.4GB 를 쓰는 평가"는 평가 4.7GB 와 같은 GPU 에 상주하는 다른 프로젝트의 학습 10.7GB 를 합친 값이었다(manager 의 18:55 보고). 이 런의 메모리는 약 19GB 다(그 학습과 함께 합계 29.8GB / 32.6GB). user 가 monitoring 세션에 한 지시("sga 에서 rgb 제외한걸 우선적으로", manager 가 전한 원문)에 따라 전 센서 S DELIVER s821 의 남은 평가(test 결측 15조합 · 부분 결측 r=0.5 · 센서 고장 5분할)를 멈추고 18:55 에 기동했다. 속도 2.31 it/s, 40 epoch 약 7.2시간(manager 실측). 사전 기준과 설정은 바뀌지 않았다.
