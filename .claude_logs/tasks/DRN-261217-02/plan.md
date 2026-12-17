착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261217-02 · 구조 안내 어댑터의 잔차에 센서 축 세기 게이트를 넣는 판, MUSES 4센서 ViT-L s2 — 계획

- id: DRN-261217-02 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-17, 세션 "mmsam | manuscript discussion"(method).
- user 지시: monitoring 세션에 직접 "모델별로 다르게 아키텍처 만들 수는 없으니까 그 센서가 다른센서에 영향줄수 있게 하는 sga 한다는거 해야하지 않을까"(inbox method `20261217-160826-request-05803081`). 이 세션에 직접 "1,2랑 유사한거같은데 fable 사용해서 비교해봐".
- 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261217-02`. 두 안의 비교와 선행 대조는 `.claude_logs/decisions/2026-12-17-sga-cross-sensor-influence-options.md`.

## 1. 무엇을 보는 실험인가

값 교환 팔(DRN-261217-01)과 같은 조건의 대조 팔이다. 내용은 센서 사이를 건너가지 않고, 각 센서의 어댑터 보정 세기만 센서 축 softmax 로 묶는다. 내용 없이 세기만 센서끼리 묶어도 결측 예측이 좋아지는지를 본다.

| 같은 시드 s2, MUSES 공식 val 250장, 평가 1536 | 공식 val | 결측 15조합 | RGB 없는 7조합 |
|---|---|---|---|
| 단일 패스(어댑터 없음) | 82.06 | 64.67 | 45.36 |
| 전 센서 공유 안내(DRN-261214-03) | 81.33 | 65.00 | 46.65 |
| 센서별 안내(DRN-261216-02, 이 항목의 기준 구성) | 81.75 | 64.90 | 46.19 |

수치의 원본은 `tasks/DRN-261216-01/analysis.md` 의 원본 보관 절(NAS).

## 2. 설정

- 바꾼 변수: `MODEL.SGA.RES_GATE: sensor_softmax` 하나(기준 구성 대비). 부수 = SAVE_DIR.
- 기준 구성 = 센서별 안내 판(DRN-261216-02: `OFFSET_HEAD: per_sensor`, `GUIDE_CONTRAST: true`, 전 센서 적용). 시드 20260902, 40 epoch, 768 크롭, 배치 1.
- config: `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCGL_s2_768.yaml`(md5 6daa97284a9c7d3fa22cf53c8202e3d2). 경로는 drone-demo 기준이다. 다른 서버에 올릴 때는 경로 키만 바꿔 파생한다.

구조
- 센서별 머리가 게이트 로짓 한 채널을 더 낸다. 지점 k 에서 `g = A · softmax_s(γ_s(p))`(A = 적용 센서 수).
- `X_s ← X_s + α_k · g_s(p) · U_s(…)`. 배율은 정규화(LayerNorm2d) 뒤의 잔차에 곱한다. 변조에 걸면 정규화가 세기를 지운다(`tasks/DRN-261216-02/plan.md` 3-2).
- 켠 직후에는 로짓이 0 이라 `g = 1` 이고 기준 구성과 같다.

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

- 진행(셋 다, 평가 1536): 결측 15조합 ≥ 65.90, RGB 없는 7조합 평균 ≥ 48.19, 공식 val ≥ 81.61.
- 기각: 결측 15조합 ≤ 65.00, 또는 RGB 없는 7조합 평균 ≤ 46.65, 또는 공식 val < 81.41.
- 그 사이는 보류(둘째 시드).
- 논문 구조로 삼는 조건(별도): 공식 val ≥ 81.92 이고 결측 15조합 ≥ 65.67 이며 DELIVER 에서 같은 방향이 확인될 때.
- 표본: 1시드. 공식 val 의 시드 간 표준편차는 과거 3시드에서 0.14 였다. 결측 15조합의 시드 편차는 잰 적이 없다.

기제 기록(판정 기준 아님): 게이트를 끈 토글의 차이(`tools/module_ablation.py --toggles sga_off,sga_gate_off`, 정상 입력과 `--zero-modals img`). 게이트 값의 위치별 · 센서별 통계. 게이트의 위치별 표준편차가 0.05 미만이면 "게이트가 상수로 수렴했다"로 적는다.

## 4. 배치 · 평가 (manager · analysis)

- **보류: user 가 직접 동의하기 전에는 배치하지 않는다(5절).**
- GPU 1장. 도는 작업을 멈추지 않는다. 학습 약 7.5시간 + 평가 약 3.5시간(기준 구성 실측과 같은 수준).
- 기동 확인값(허브 CPU 에서 이 config 로 모델을 만들어 확인): `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=1,801,908 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True exchange=none res_gate=sensor_softmax`, `total_trainable=75,764,753`.
- `backbone=vit_large_patch16_dinov3`, `falling back` 없음, iteration 전진, 첫 val 통과.
- 공식 val(1024 · 1536), 결측 15조합(1536 고정, 조합별 표), 낮 · 밤, test zip(4센서, 제출은 user).
- 평가 config 는 학습 config 에서 파생해 `MODEL.SGA` 블록을 그대로 둔다(`missing=0 unexpected=0`).
- `tools/probe_sensor_reliance.py --split val --max-imgs 250`(평가 1024, summary.md 4 · 5절).

## 5. 읽을 때 주의

- 이 구성은 가설 대장 H32 의 재시도 금지 문구("영역·이미지 단위 센서 선택·가중 게이트")에 해당한다. user 가 두 안의 비교를 직접 지시해("1,2랑 유사한거같은데 fable 사용해서 비교해봐") 대조 팔로 등록했다. 이 세션의 예상은 "차이 없음"이다. **기동은 user 의 직접 동의 뒤에만 한다.** 2026-12-17 현재 등록만 했고(상태 idea) manager 에게는 올리지 말라고 알렸다.
- GPU 실행은 확인하지 못했다. CPU 확인 내용은 `log.md` 에 있다.

## 정정
