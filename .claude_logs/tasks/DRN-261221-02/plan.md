착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261221-02 · 구조 안내 어댑터의 신뢰도 감독 교환 + 복원 감독(팔 B), MUSES 4센서 ViT-L s2 — 계획

- id: DRN-261221-02 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-21, 세션 "mmsam | manuscript discussion"(method). 상태 idea(기동은 user 확인 뒤).
- user 지시(2026-12-21): 이 세션에 직접 "해야할게 생겼어 sga 관련 모델 분석결과를 통한 추가구조안이야". analysis 세션에 직접(inbox method `20261221-133126-request-91f04bd7` 로 전달) "를 하게 해야하잖아 분석결과를 method 세션에게 보내볼래?"("를" = "한 센서가 망가지면 그 센서의 보정 세기를 내리고 다른 센서를 올린다").
- 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261221-02`. 구조 · 근거 · 선행 대비 위치는 `.claude_logs/decisions/2026-12-21-sga-reliability-supervised-exchange-proposal.md`.

## 1. 무엇을 보는 실험인가

팔 A 는 교환의 무게만 바로잡는다. 값 교환 판은 교환을 쓰면서도 결측 평균이 기준 구성과 같았다(64.92 대 64.90). 이 팔은 손상된 위치에서 어댑터를 거친 흐름의 특징이 같은 센서의 깨끗한 입력이 냈을 특징에 가까워지게 감독해, 교환되는 값이 빠진 센서의 대역이 되도록 가르친다.

| 같은 시드 s2, MUSES 공식 val 250장, 평가 1536 | 공식 val | 결측 15조합 | RGB 없는 7조합 |
|---|---|---|---|
| 단일 패스(어댑터 없음) | 82.06 | 64.67 | 45.36 |
| 센서별 안내(DRN-261216-02, 기준 구성) | 81.75 | 64.90 | 46.19 |
| 값 교환(DRN-261217-01) | 82.05 | 64.92 | 45.82 |
| 세기 게이트(DRN-261217-02) | 81.81 | 64.87 | 45.87 |

## 2. 설정

- 바꾼 것: 팔 A(DRN-261221-01) 대비 `MODEL.SGA.RESTORE_W: 0.5` 하나. 부수 = SAVE_DIR.
- 시드 20260902, 40 epoch, 768 크롭, 배치 1. config: `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCRXSL_s2_768.yaml`(md5 3f62f0ee65dee3130ce3d7367838e09f). 경로는 drone-demo 기준이다. 다른 서버에 올릴 때는 경로 키만 바꿔 파생한다.
- 구조(제안서 2절): 신뢰도 머리 `R_s`(입력 = 고해상 곁가지의 구조 특징 · 센서별 국소 대비 · 그 센서 자신의 구조 특징, 출력 = 네 지점의 신뢰도 로짓), 목표 = exp(−특징 거리 / 0.3), 혼합 무게 `w = softmax_j(κ_k · 신뢰도_j + β_k · [j = 자기])`.
- 학습기는 손상된 센서의 깨끗한 입력을 모델에 함께 넘긴다(`sga_clean`). 추론 때는 쓰지 않는다.

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

기제
| # | 측정(MUSES 공식 val 균등 표본 120장, 평가 1536, `tools/sga_rel_stats.py`) | 통과 기준 |
|---|---|---|
| M1 | 센서 하나를 0 으로 채웠을 때 그 센서의 평균 신뢰도 ÷ 정상 입력에서의 값 | 네 센서 모두 0.5 이하 |
| M2 | 센서 하나의 왼쪽 절반만 0 으로 채웠을 때 가린 쪽 ÷ 안 가린 쪽 평균 신뢰도 | 네 센서 모두 0.5 이하 |
| M3 | 0 으로 채운 센서의 값이 다른 세 흐름에서 받는 혼합 무게, 그 센서 흐름의 자기 무게 | 네 지점 가운데 셋 이상에서 0.05 이하, 0.3 이하 |
| M4 | 정상 입력에서 네 센서의 평균 신뢰도 | 모두 0.8 이상 |
| M5 | RGB 를 0 으로 채운 입력에서 `sga_rel_uniform` 토글의 차이(val 250장, 낮 · 밤 평균) | 0.5 이상 하락 |

점수
- 진행(셋 다, 평가 1536): 결측 15조합 ≥ 65.90, RGB 없는 7조합 ≥ 48.19, 공식 val ≥ 81.61.
- 기각: 결측 15조합 ≤ 65.00, 또는 RGB 없는 7조합 ≤ 46.65, 또는 공식 val < 81.41.
- 그 사이는 보류(둘째 시드). 기제 기준과 점수 기준은 따로 판정한다.
- 종료 규칙: 팔 A(DRN-261221-01)와 팔 B(DRN-261221-02)가 모두 점수 기각이면 구조 안내 어댑터의 게이트 · 교환 · 신뢰도 계열을 닫는다.

예측(결과 전): 기제는 통과하고, RGB 없는 7조합은 기준 구성 대비 0 ~ +2 로 진행 기준(+2.0)을 넘을 가능성은 낮다(추정).

## 4. 배치 · 평가 (manager · analysis)

- GPU 1장. 도는 작업을 멈추지 않는다. 학습 7 ~ 8시간(추정) + 평가 약 3.5시간.
- 기동 직후 확인: `[SGA]` 줄 끝의 `exchange=reliability res_gate=none rel_head=private rel_target=featdist …`, `params=2,087,100`, `total_trainable=76,049,945`, `restore_w=0.5`, `[SGA-REL] first step: rel=… restore=…` 줄, `backbone=vit_large_patch16_dinov3`, `falling back` 없음, iteration 전진.
- 조기 점검(판정 아님): epoch 5 체크포인트에서 `tools/sga_rel_stats.py --max-imgs 30` 의 M1 값이 0.7 이하인지. 아니면 배선을 다시 본다.
- 평가 묶음: 공식 val 1024 · 1536, 결측 15조합 1536(조합별 표), test zip(4센서, 제출은 user), `tools/sga_rel_stats.py`(val 120장, 1536), `tools/module_ablation.py`(평가 1536, val day,night 250장, 토글 `sga_off,sga_xchg_off,sga_rel_uniform,sga_rel_oracle`)를 정상 입력 · `--zero-modals img` · `--zero-modals img,event,radar` 세 번.

## 5. 읽을 때 주의

- 이 계열은 과거에 세 번 점수를 올리지 못했다(제안서 1절 R5 · R6, 3절). 기제가 통과해도 점수가 오르지 않을 수 있다.
- 신뢰도의 감독은 합성 손상으로만 만들어진다. 자연 열화(안개 · 야간)에서의 신뢰도는 주장하지 않는다.
- GPU 실행은 이 세션이 확인하지 못했다. CPU 확인 내용은 `log.md`.

## 정정

- 2026-12-22(실행 전): 설계를 수정판으로 바꿨다. 팔 A(DRN-261221-01) 중간 점검에서 신뢰도 정답과 머리 입력의 결함 두 가지를 확인했고, 이 항목은 같은 정답 · 머리를 쓴다.
  - config: `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCRXHSL_s2_768.yaml`(md5 cf88d436c630d4471a8b79c5400b6e8b). 위 본문의 `…A2L9sgaPerCRXSL…` 는 쓰지 않는다.
  - 바뀐 것: `REL_TARGET` featdist → hybrid, `REL_INPUT: raw` 추가. 복원 감독(`RESTORE_W 0.5`)은 그대로다. 비교 대상은 팔 A 수정판(DRN-261222-01)이다.
  - 기준: 기제 M2 · M3 를 `tasks/DRN-261222-01/plan.md` 3절과 같게 바꿨다. 점수 기준은 그대로다. 정본은 `lab-plan show DRN-261221-02`(edit 이력에 사유).
  - 기동 직후 확인값: `params=2,089,740`, `total_trainable=76,052,585`, `rel_target=hybrid … restore_w=0.5 rel_input=raw`.
  - 기동은 user 확인 뒤에 다시 요청한다. monitoring 세션이 체인에서 이 항목의 옛 config 를 빼 두었다.

