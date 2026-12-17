착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261217-01 · 구조 안내 어댑터에 센서 간 값 교환을 넣는 판, MUSES 4센서 ViT-L s2 — 계획

- id: DRN-261217-01 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-17, 세션 "mmsam | manuscript discussion"(method).
- user 지시: monitoring 세션에 직접 "모델별로 다르게 아키텍처 만들 수는 없으니까 그 센서가 다른센서에 영향줄수 있게 하는 sga 한다는거 해야하지 않을까"(inbox method `20261217-160826-request-05803081`). 이 세션에 직접 "1,2랑 유사한거같은데 fable 사용해서 비교해봐".
- 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261217-01`. 두 안의 비교와 선행 대조는 `.claude_logs/decisions/2026-12-17-sga-cross-sensor-influence-options.md`.

## 1. 무엇을 보는 실험인가

지금까지의 구조 안내 어댑터는 센서끼리 볼 자리(오프셋 · 변조)만 주고받고 값은 각자 자기 특징에서만 모았다. RGB 를 0 으로 채우면 RGB 흐름만으로 낸 예측은 어느 판에서도 5 ~ 9 mIoU 로 비어 있다. 이 판은 받는 센서가 다른 센서의 병목 특징을 위치별 무게로 섞어 모은다. 비어 있거나 약한 흐름을 다른 센서의 내용으로 채우면 결측 예측이 좋아지는지를 본다.

| 같은 시드 s2, MUSES 공식 val 250장, 평가 1536 | 공식 val | 결측 15조합 | RGB 없는 7조합 |
|---|---|---|---|
| 단일 패스(어댑터 없음) | 82.06 | 64.67 | 45.36 |
| 전 센서 공유 안내(DRN-261214-03) | 81.33 | 65.00 | 46.65 |
| 센서별 안내(DRN-261216-02, 이 항목의 기준 구성) | 81.75 | 64.90 | 46.19 |

수치의 원본은 `tasks/DRN-261216-01/analysis.md` 의 원본 보관 절(NAS).

## 2. 설정

- 바꾼 변수: `MODEL.SGA.EXCHANGE: guided` 하나(기준 구성 대비). 부수 = SAVE_DIR.
- 기준 구성 = 센서별 안내 판(DRN-261216-02: `OFFSET_HEAD: per_sensor`, `GUIDE_CONTRAST: true`, 전 센서 적용). 시드 20260902, 40 epoch, 768 크롭, 배치 1.
- config: `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCXL_s2_768.yaml`(md5 0b33342254c3a6ddeea0eb670c322503). 경로는 drone-demo 기준이다. 다른 서버에 올릴 때는 경로 키만 바꿔 파생한다.

구조
- 사전 패스: 센서 루프 전에 gradient 없이 각 센서를 어댑터 없이 한 번 통과시켜 삽입 지점 4곳의 특징을 얻는다(LoRA 만 적용된 백본 특징, detach).
- 받는 센서 s, 지점 k: `Z_s = B_s + λ_k · 빌림_s(p) · Σ_{j≠s} a_{s←j}(p) · D_j(X̃_j)`, 이어서 `X_s ← X_s + α_k · U_s(DCN(Z_s; 오프셋, 변조))`.
- `a_{s←j}` 는 받는 센서의 머리가 내는 출처 센서 축 softmax, `빌림` 은 2·sigmoid, `λ_k` 는 0 에서 시작하는 지점별 스칼라다. 머리의 입력은 공유 구조 특징과 센서별 국소 대비다.
- 다른 센서의 특징을 줄이는 투영은 그 센서 자신의 축소 투영 `D_j` 를 그대로 쓴다(새 투영 없음).
- 켠 직후에는 `λ_k = 0` 이라 기준 구성과 같고, 되돌리는 투영이 0 초기화라 어댑터 없는 모델과도 같다.
- 추론 때 백본 forward 가 센서마다 한 번씩 더 든다.

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

- 진행(셋 다, 평가 1536): 결측 15조합 ≥ 65.90, RGB 없는 7조합 평균 ≥ 48.19, 공식 val ≥ 81.61.
- 기각: 결측 15조합 ≤ 65.00, 또는 RGB 없는 7조합 평균 ≤ 46.65, 또는 공식 val < 81.41.
- 그 사이는 보류(둘째 시드).
- 논문 구조로 삼는 조건(별도): 공식 val ≥ 81.92 이고 결측 15조합 ≥ 65.67 이며 DELIVER 에서 같은 방향이 확인될 때.
- 표본: 1시드. 공식 val 의 시드 간 표준편차는 과거 3시드에서 0.14 였다. 결측 15조합의 시드 편차는 잰 적이 없다.

기제 기록(판정 기준 아님): RGB 를 0 으로 채운 입력에서 교환을 끈 토글의 차이(`tools/module_ablation.py --zero-modals img --toggles sga_off,sga_xchg_off`, 평가 1536). 교환을 꺼도 차이가 0.2 이하면 "교환 경로가 쓰이지 않았다"로 적는다. 출처 무게 · 빌림 배율의 통계.

## 4. 배치 · 평가 (manager · analysis)

- GPU 1장. 도는 작업을 멈추지 않는다. 학습 시간이 기준 구성(약 7.5시간)보다 30% 안팎 늘 것으로 본다(추정). CPU 의 ViT-B 평가 forward 는 1.46초에서 2.59초로 늘었다.
- 기동 확인값(허브 CPU 에서 이 config 로 모델을 만들어 확인): `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=1,860,712 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True exchange=guided res_gate=none`, `total_trainable=75,823,557`.
- `backbone=vit_large_patch16_dinov3`, `falling back` 없음, iteration 전진, 첫 val 통과.
- 공식 val(1024 · 1536), 결측 15조합(1536 고정, 조합별 표), 낮 · 밤, test zip(4센서, 제출은 user).
- 평가 config 는 학습 config 에서 파생해 `MODEL.SGA` 블록을 그대로 둔다(`missing=0 unexpected=0`).
- `tools/probe_sensor_reliance.py --split val --max-imgs 250`(평가 1024, summary.md 4 · 5절).

## 5. 읽을 때 주의

- 가장 가까운 과거 판정은 P51 CMLC(백본 블록 경계의 센서 간 저랭크 결합, 같은 시드 짝 −0.82, 가설 대장 H19 반증)다. 그때와 다른 점: 결측 · 손상 입력으로 학습한다, 무게와 표본 위치를 입력 수준의 구조 · 국소 대비에서 정한다, 다른 센서의 어댑터 적용 전 특징을 읽는다. 등록 때 걸린 관련 항목: DRN-260926-29 · DRN-260926-67(매 블록 센서 간 교환 어댑터, 실행된 적 없는 idea), DRN-260926-80(P51).
- GPU 실행은 확인하지 못했다. CPU 확인 내용은 `log.md` 에 있다.

## 정정
