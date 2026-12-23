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

## 2026-12-22 16시대 구현 위임과 기동 동의

- user 직접 동의(이 세션, 2026-12-22): "응 구현 맡기고 기동 요청해줘 근데 그 단독진단이랑 제안하는 안이랑 연관성이 있는거야?". 물은 내용 = "L0 · L1 · L2 구현을 코딩 워커에 맡기고, CPU 확인이 끝나면 monitoring 세션에 LiDAR 단독 세 런(합계 약 7 ~ 10 GPU시간)을 빈 GPU 가 생기는 대로 기동해 달라고 요청해도 되겠습니까".
- 연관성 답(이 세션): L2 는 제안 구조(전용 희소 인코더 → 동결 DINOv3 블록 6 · 12 · 18 주입)를 LiDAR 흐름 하나에만 붙인 것이고 같은 모듈을 4센서에 쓴다. 4센서에서는 LiDAR 의 총 기여가 +0.74 라 특징 개선이 시드 편차(0.14)에 묻힐 수 있어, 필요조건을 단독 학습으로 먼저 가른다. 통과해도 4센서 이득은 보장되지 않는다.
- 구현 위임: `llm-route run`(분류 T2, 작성 gpt1 → labcode, 교차 검수 labcode). 지시문 `/home/jemo/.claude/jobs/f00bac8d/tmp/sparse_enc/spec_impl.md`(축소 플래그, `semseg/models/reliadino/sparse_inject.py`, 인코더 탭 훅 연결, 모델 config 읽기, 분석 토글, config 6개, `tools/smoke_sparse_inject.py`). 검증 명령 = 새 스모크 + `tools/smoke_sga.py` + 평가 하네스 가드.
- 기존 config 13종의 state_dict 해시를 변경 전 코드(1c4b736)에서 다시 찍어 두었다(변경 뒤 대조용).

## 2026-12-22 16시 구현 회수와 검수 (이 세션)

- 위임 결과: `llm-route run` 은 작성 단계 뒤 `오류: RuntimeError` 로 끝났고 요약 JSON 이 비었다(원인 미확인). 워커 변경 12개 파일은 llm-route 작업 사본(`~/.local/state/llm-route/worktrees/port-matchteacher-muses-mcubes-20261222-154243-34d7279c`, 브랜치 `llm-route/20261222-154243-34d7279c`)에 staged 로 남아 있어 patch 로 회수했다(md5 4809366b1648229d8b5a0d5defc266b4). 교차 검수는 돌지 않았다.
- 이 세션이 직접 더한 것(두 곳): `encoder.set_grad_checkpointing` 에 주입기가 붙어 있으면 거부하는 가드(센서 하나 모델은 기존 ISSUE-027 가드에 걸리지 않으므로), `_sparse_resample_cfg` 에 플래그가 켜졌을 때만 `[SPARSE-RESAMPLE] mode=... keys=...` 한 줄 출력(기동 확인용, 기본값에서는 출력 없음).
- 코드 검토: 플래그 끔 경로는 지금 코드와 같은 분기를 탄다. `_tap_hook` 은 SGA → 희소 주입 순서로 패치 토큰만 바꾸고, 둘 다 꺼져 있으면 지금처럼 아무것도 반환하지 않는다. 주입기는 SGA 뒤(모듈 생성 순서 맨 끝)에 만들어 기존 모듈의 초기화 난수를 바꾸지 않는다. `forward_coupled`(CMLC)와의 조합은 명시적으로 막는다.
- 검증(이 세션이 직접 실행):
  - `tools/smoke_sparse_inject.py` 12항목 ALL PASS(4.5초), `tools/smoke_sga.py` ALL PASS, `tools/eval_harness_guard.py --check` OK(가드 8파일 불변).
  - 기존 config 13종의 state_dict 해시가 변경 전과 같다(`sd_hash.py`, 12-21 기록과도 같음).
  - 실제 MUSES val(8칸 × 2장)에서 L1 평가 변환(저장소 구현)의 LiDAR 거리 ÷ 같은 자리 유효 점 평균: 768 중앙값 1.000 · ±10% 안 0.995, 1536 중앙값 1.000 · 0.998.
  - DINOv3 ViT-L 사전 학습 가중치로 LiDAR 단독 모델을 만들어 실제 학습 표본 하나로 학습 모드 forward · backward(CPU, 768): L0 학습 파라미터 52,142,312, 손실 유한(CE 4.185, aux = aux_ce · vicreg · m2f_loss). L2 는 `[SPARSE-INJECT] modals=['lidar'] blocks=[6, 12, 18] slots=[0, 1, 2] hidden=32 enc_dim=256 params=1,200,800`, 학습 파라미터 53,343,112, 손실 유한, gamma 세 개에 grad(11.07 · 4.55 · 1.48), proj grad 0(gamma 가 0 에서 시작하므로 정상).
- 확인하지 못한 것: GPU · bfloat16 학습, 학습 스크립트 전체 경로(옵티마이저에 주입기 파라미터가 들어가는지는 학습 파라미터 수로만 확인), DDP.

## 2026-12-22 16시 등록 갱신과 기동 요청

- 코드 · config 는 develop 9bdfe9a(허브 반영). `lab-plan edit` 로 configs 6개를 붙이고 `lab-plan status ... queued`(사유 = 위 user 직접 동의).
- 기동 요청: manager 수신함 `20261222-160433-launch_request-748cb1d6`(전문: 기동 확인 기준 · 평가 묶음 · 결과 보낼 곳) + "MMSAM | monitoring" 세션에 SendMessage. 순서 = L0 · L1 먼저, L2 다음. drone-demo 의 지금 순서(팔 A test 예측 → DRN-261221-03 → DELIVER 공개 벤치 키트)는 그대로 두고, 배치 판단은 monitoring.
- llm-route 작업 사본(`~/.local/state/llm-route/worktrees/port-matchteacher-muses-mcubes-20261222-154243-34d7279c`)은 남아 있다. `llm-route clean` 이 작업 기록 파일이 없어 `FileNotFoundError` 로 실패했다(RuntimeError 로 끝나 기록이 쓰이지 않은 것으로 보인다). 그 안의 변경은 9bdfe9a 에 모두 반영됐다.

- 2026-12-23 14시대: user 가 "예전 7×7 결과를 확인하지 않고 2×2 가 맞다고 정할 수 있느냐"고 물어 입력 표현을 다시 쟀다(`input_representation_check.md`). 지금 LiDAR 지도에 움직임 보정이 꺼져 있다는 것, 최댓값 확대가 먼 배경으로 작은 물체를 덮는다는 것을 확인했다. 입력 비교 세 팔은 제안만 했고 등록하지 않았다.
