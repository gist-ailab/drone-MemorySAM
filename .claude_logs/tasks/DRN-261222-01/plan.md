착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261222-01 · 신뢰도 감독 교환 수정판(팔 A 수정판), MUSES 4센서 ViT-L s2 — 계획

- id: DRN-261222-01 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-22, 세션 "mmsam | manuscript discussion"(method). 상태 idea(기동은 user 확인 뒤).
- 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261222-01`. 구조와 배경은 `.claude_logs/decisions/2026-12-21-sga-reliability-supervised-exchange-proposal.md`(9절이 이 수정).

## 1. 무엇을 보는 실험인가

팔 A(DRN-261221-01, 신뢰도 감독 교환)는 "신뢰도를 직접 가르치면 센서 손상에 반응한다"를 보려던 실험인데, 구현 두 곳 때문에 그 가설을 시험하지 못했다(`tasks/DRN-261221-01/log.md` 의 2026-12-22 05시 절).

| 결함 | 측정(팔 A epoch 19, 실제 MUSES val) | 고친 것 |
|---|---|---|
| 정답이 빠진 센서에서 낮지 않다 | LiDAR · event · radar 를 통째로 지워도 정답 0.33 ~ 0.91 | `REL_TARGET: hybrid`: 통째 결측 0, 구조적 손상은 min(특징 거리 값, 1 − 입력이 실제로 바뀐 비율), 광학 손상은 특징 거리 값 |
| RGB 머리가 손상을 볼 입력이 없다 | RGB 를 지워도 머리 입력 변화 0.19(다른 센서 0.80 ~ 1.16), 예측 0.76 ~ 0.86 | `REL_INPUT: raw`: 센서 원본에서 잰 4채널을 별도의 작은 가지로 받아 로짓에 더한다 |

이 수정판으로 기제(손상에 반응하는가)와 점수(결측 예측이 오르는가)를 따로 본다.

## 2. 설정

- 바꾼 것: 팔 A 대비 `MODEL.SGA.REL_TARGET` featdist → hybrid, `MODEL.SGA.REL_INPUT: raw` 추가. 부수 = SAVE_DIR.
- 시드 20260902, 40 epoch, 768 크롭, 배치 1. config: `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCRXHL_s2_768.yaml`(md5 3f338b299c258849277a7cc469c1544b).
- 원본 통계 4채널: 위치별 0 이 아닌 화소 비율, 위치별 표준편차 ÷ 이미지 평균, 위치별 절댓값 평균 ÷ 이미지 평균, 센서에 값이 하나라도 있는가. gradient 없음.
- 신뢰도 로짓 = 기존 머리(구조 특징 입력) + 새 가지(원본 통계 입력). 혼합 규칙과 그 밖의 구조는 팔 A 와 같다.

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

기제
| # | 측정(MUSES 공식 val 균등 표본 120장, 평가 1536, `tools/sga_rel_stats.py`) | 통과 기준 |
|---|---|---|
| M1 | 센서 하나를 0 으로 채웠을 때 그 센서의 평균 신뢰도 ÷ 정상 입력에서의 값 | 네 센서 모두 0.5 이하 |
| M2 | RGB 의 왼쪽 절반만 0 으로 채웠을 때 가린 쪽 ÷ 안 가린 쪽 평균 신뢰도 | 0.5 이하. LiDAR · event · radar 는 기록만 |
| M3 | 0 으로 채운 센서: 자기 흐름의 자기 무게, 다른 세 흐름이 그 센서에서 받는 무게 ÷ 정상 입력 때의 값 | 0.3 이하, 0.2배 이하(각각 네 지점 가운데 셋 이상, 네 센서 모두) |
| M4 | 정상 입력에서 네 센서의 평균 신뢰도 | 모두 0.8 이상 |
| M5 | RGB 를 0 으로 채운 입력에서 `sga_rel_uniform` 토글의 차이(val 250장, 낮 · 밤 평균) | 0.5 이상 하락 |

- M2 를 RGB 로 한정한 까닭: LiDAR · event · radar 는 입력의 78 ~ 90% 가 원래 0 이라 가려진 빈 곳과 원래 빈 곳을 입력에서 가를 수 없고, 정답도 "입력이 실제로 바뀐 비율"이라 빈 곳에서는 내려가지 않는다.
- M3 둘째 조건을 비율로 바꾼 까닭: 팔 A 의 "0.05 이하"는 초기값(다른 센서 무게 약 0.017)에서도 충족돼 기준 구실을 못 했다.

점수(팔 A 와 같은 문턱, 평가 1536)
- 진행(셋 다): 결측 15조합 ≥ 65.90, RGB 없는 7조합 ≥ 48.19, 공식 val ≥ 81.61.
- 기각: 결측 15조합 ≤ 65.00, 또는 RGB 없는 7조합 ≤ 46.65, 또는 공식 val < 81.41. 그 사이는 보류(둘째 시드).
- 종료 규칙(제안, user 확인 필요): 팔 A 는 구현 결함으로 가설을 시험하지 못했으므로, 이 항목과 팔 B 수정판(DRN-261221-02)이 모두 점수 기각이면 구조 안내 어댑터의 게이트 · 교환 · 신뢰도 계열을 닫는다.

예측(결과 전): 기제 M1 · M3 · M4 와 M2(RGB)는 통과, M5 는 불확실. 점수는 기각 기준 근처(결측 15조합 64.6 ~ 65.6). 빠진 센서의 흐름이 실제로 다른 센서 값으로 채워지므로 RGB 없는 7조합이 ±1 이상 움직일 수 있고 방향은 모른다.

## 4. 배치 · 평가 (manager · analysis)

- GPU 1장. 도는 작업을 멈추지 않는다. 학습 약 7시간 40분(팔 A 실측: RTX 5090, 2.1 it/s, epoch 당 약 11분 22초, GPU 26GB) + 평가 약 3.5시간.
- 기동 직후 확인: `[SGA]` 줄 끝의 `exchange=reliability res_gate=none rel_head=private rel_target=hybrid rel_sup_w=0.2 rel_detach=True restore_w=0.0 rel_input=raw`, `params=2,089,740`, `total_trainable=76,052,585`, `[SGA-REL] first step: rel=… restore=0.0000` 줄, `backbone=vit_large_patch16_dinov3`, `falling back` 없음, iteration 전진.
- 조기 점검(판정 아님): epoch 5 체크포인트로 `tools/sga_rel_stats.py --max-imgs 8`(평가 크기 512, CPU 에서 10분 안쪽)의 M1 이 네 센서 모두 0.7 이하인지. 팔 A 에서 1024 · 30장으로 돌린 CPU 점검은 조건당 35분이 걸려 쓸 수 없었다.
- 평가 묶음: 공식 val 1024 · 1536, 결측 15조합 1536(조합별 표), test zip(4센서, 제출은 user), `tools/sga_rel_stats.py`(val 120장, 1536. 출력의 "학습된 스칼라" 표 포함), `tools/module_ablation.py`(평가 1536, val day,night 250장, 토글 `sga_off,sga_xchg_off,sga_rel_uniform,sga_rel_oracle`)를 정상 입력 · `--zero-modals img` · `--zero-modals img,event,radar` 세 번.

## 5. 읽을 때 주의

- GPU 전 확인은 "머리의 입력에 정보가 있는가"를 본 것이다(머리만 600 step). 전체 학습에서 같은 값이 나온다는 보장은 아니다.
- 신뢰도의 감독은 합성 손상으로만 만들어진다. 자연 열화(안개 · 야간)에서의 신뢰도는 주장하지 않는다.
- 이 계열은 과거에 세 번 점수를 올리지 못했다(제안서 1절 R5 · R6, 3절).

## 정정
