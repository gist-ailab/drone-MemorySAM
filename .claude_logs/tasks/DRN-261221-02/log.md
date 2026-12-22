append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-21 | 제안 · 구현 · 검수 · 등록 · 설정(세션 "mmsam \| manuscript discussion", method) | `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCRXSL_s2_768.yaml` | 아래 2026-12-21 절 |

## 2026-12-21 구현과 검수

- 추가한 옵션(`MODEL.SGA`, 기본값에서는 지금과 같다): `REL_HEAD: none | private`, `REL_TARGET: label | featdist`, `REL_TAU`, `REL_SUP_W`, `REL_DETACH`, `REL_SELF_BIAS`, `REL_SHARP`, `RESTORE_W`, 그리고 `EXCHANGE` · `RES_GATE` 의 값 `reliability`. 분석 토글 `sga_rel_uniform` · `sga_rel_oracle` · `sga_xchg_oracle`(`tools/module_ablation.py`), 통계 도구 `tools/sga_rel_stats.py`.
- 학습기(`train_reliadino.py`): 모델이 깨끗한 입력을 필요로 할 때만(`_sga_needs_clean`) 단일 패스 분기에서 `sga_clean` 으로 넘기고, `aux['sga_rel']` · `aux['sga_restore']` 를 total 에 더한다. 그 밖의 경로는 변경 전과 같다.
- 작성 = 코딩 워커(codex), 설계 · 검수 = 이 세션. 독립 검수 = 별도 세션(연구실 계정 Claude Opus 4.8, 읽기 전용, 렌즈 9개).
- 확인(모두 CPU)
  - `tools/smoke_sga.py` 50항목 통과(기존 42 + 신뢰도 8), `tools/smoke_probe_sensor_reliance.py` 통과, 평가 하네스 가드 통과.
  - 기존 설정 13종(단일 패스, 공유 안내, 자기 특징 안내, 값 주입, RGB 제외, 고해상 경로 센서 선택, 센서별 머리 세 가지와 그 RGB 제외판, 값 교환, 세기 게이트, 둘 다)의 state_dict 해시가 변경 전과 같다. 아래 검증 추가(3건) 뒤에는 4종(단일 패스, 센서별 안내, 값 교환, 세기 게이트)만 다시 대조했고 같다.
  - 실제 모델(DELIVER ViT-B, 256 크롭, 무작위 가중치), 팔 A 구성: 켠 직후의 출력이 어댑터 없는 모델과 같다(평가 · 학습 모드 차이 0). 초기 신뢰도 로짓 2.0, 혼합 무게의 센서 축 합 1, 초기 자기 무게 0.9479(= e^4 / (e^4 + 3)).
  - 같은 모델에 손상 입력(센서 1 통째 결측, 센서 2 왼쪽 절반 가림)을 준 학습 forward: 특징 거리 목표가 정상 센서 1.0, 통째 결측 센서 평균 0.041, 절반 가린 센서는 가린 쪽 0.041 · 안 가린 쪽 1.000 이다. 깨끗한 사전 패스는 손상된 두 센서에서만 돈다.
  - gradient: 신뢰도 손실만 걸면 머리 `R` 만 gradient 를 받는다(머리 밖으로 샌 파라미터 0개). 전체 손실로는 어댑터의 모든 파라미터가 0 이 아닌 gradient 를 받는다.
  - 토글: `sga_off` 는 어댑터 없는 모델과 같은 출력, `sga_xchg_off` · `sga_rel_uniform` · `sga_rel_oracle` 은 출력을 바꾸고 복원된다. 신뢰도를 "센서 1 이 빠졌다"로 덮으면 센서 1 의 값이 다른 흐름에서 받는 무게가 최대 1.1e-07, 자기 흐름에서 최대 1.1e-04 다.
  - 실제 학습 스크립트(`train_reliadino.py`, DELIVER ViT-B 256 크롭, 팔 B 구성)의 CPU 루프: 첫 step 에 `[SGA-REL] first step: rel=0.1015 restore=0.1986`, 20 step 진행(손실 14.43, accumulation 16 이라 optimizer step 포함), 오류 · NaN 없음. 워크스테이션 부하가 높아 20 step 에서 멈췄다.
  - 팔 B 의 모델 수준 확인은 스모크의 작은 모델(`test_rel_model_integration`: 신뢰도 손실과 복원 손실이 함께 나오고 backward 가 된다)과 위 학습 루프로 했다. 실제 크기 모델에서 팔 B 의 통합 확인(위 팔 A 와 같은 항목)은 부하 때문에 끝까지 돌리지 못했다.
- 독립 검수 결과: 운용 전 고칠 결함 없음. 권고 세 건을 반영했다: 신뢰도 머리가 쓰는 센서가 고해상 곁가지의 센서 목록에 들어 있는지 생성 시점에 검증, `MODEL.MODAL_DROPOUT` 과 함께 쓰면 빌드에서 거부(모델이 지운 센서는 손상 라벨에 없어 목표가 틀린다), 통계 도구는 신뢰도가 forward 에 쓰이는 구성만 받는다.
- 알려진 성질: 지점별 배율 `rel_sharp` 는 모든 센서의 신뢰도가 같을 때(초기 상태) gradient 가 0 이다. 머리가 센서마다 다른 값을 내기 시작하면 gradient 가 생긴다.
- 기동 확인값(허브 CPU 에서 이 config 로 MUSES ViT-L 모델을 만들어 확인): `[SGA] … params=2,087,100 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True exchange=reliability res_gate=none rel_head=private rel_target=featdist rel_sup_w=0.2 rel_detach=True restore_w=0.5`, `total_trainable=76,049,945`(팔 A 와 같다. 복원 감독은 파라미터를 더하지 않는다). 같은 모델로 손상 입력(센서 하나 통째 결측) 학습 forward + backward 를 한 번 돌렸다: 손실 유한, `sga_rel` 0.1214 · `sga_restore` 0.4967, 어댑터의 모든 파라미터가 gradient 를 받는다. 실제 크기 모델에서 팔 B 의 손실 경로는 이것으로 확인했다.
- GPU 실행은 확인하지 못했다.

## 2026-12-21 기동 동의와 요청

- user 동의(이 세션에 직접, 2026-12-21 저녁): "응 그렇게 진행해줘". 물은 내용 = 팔 A · 팔 B · 여지 확인 런을 순서대로 기동하도록 monitoring 세션에 요청하는 것, drone-demo 디스크 정리(NAS 사본 `ckpt_diag` 22G 삭제, 12월 학습 출력 폴더의 최고 체크포인트를 NAS 로 옮긴 뒤 나머지 삭제).
- lab-plan 상태 idea → queued. manager 에 기동 요청: 수신함 `20261221-175945-launch_request-bd2d741a`.
- 자리: 요청 시점(17:48 ~ 17:51 조회)에 빈 GPU 가 없었다. drone-demo 에서 값 교환 판(DRN-261217-01) 강건 평가(user 요청 수치, 끊지 않음)와 analysis 의 출처 무게 통계가 끝난 뒤 팔 A → 팔 B → 여지 확인 순서로 잇는다. amphibious-demo 가 먼저 비고 디스크가 확보되면 여지 확인은 그쪽에서 병렬로 돌린다.
- drone-demo 디스크 여유는 요청 시점에 660MB 였다. 기동 전에 위 정리가 필요하다.
- 순서 변경(user 직접 답, 같은 날 저녁 "팔 A 먼저 돌리도록 요청해줘"): drone-demo 에서 값 교환 판 MUSES 화소 무작위 지움 평가가 끝나면(12-22 00시 무렵) 팔 A 를 먼저 돌리고, DELIVER 공개 벤치 키트(약 13시간)는 팔 A 뒤로 미룬다. 순서 = 팔 A → DELIVER 공개 벤치 키트 → 팔 B → 여지 확인. manager 요청 `20261221-180528-request-5cb722ee`. 앞 줄의 "강건 평가와 출처 무게 통계가 끝난 뒤"는 이 줄로 대체한다.

## 2026-12-22 실행 전 설계 수정

- 팔 A 중간 점검의 결함 두 가지(`tasks/DRN-261221-01/log.md` 2026-12-22 05시 절)가 이 항목에도 그대로 있어, 실행 전에 설계를 수정판으로 바꿨다(plan.md 정정 절, `lab-plan edit` 이력).
- 새 항목으로 추가하려 했으나 중복 검사에 걸려 기존 항목을 고쳤다. 구현 · 검수 · GPU 전 확인은 `tasks/DRN-261222-01/log.md` 에 있다.
- monitoring 세션이 체인 체크아웃에서 옛 config 의 이름을 바꿔 자동 기동을 막았다(12-22 05시 30분 무렵).

