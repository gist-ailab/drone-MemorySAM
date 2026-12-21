append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-21 | 제안 · 구현 · 검수 · 등록 · 설정(세션 "mmsam \| manuscript discussion", method) | `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCRXL_s2_768.yaml` | 아래 2026-12-21 절 |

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
- 기동 확인값(허브 CPU 에서 이 config 로 MUSES ViT-L 모델을 만들어 확인): `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=2,087,100 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True exchange=reliability res_gate=none rel_head=private rel_target=featdist rel_sup_w=0.2 rel_detach=True restore_w=0.0`, `total_trainable=76,049,945`. 같은 모델로 손상 입력(센서 하나 통째 결측) 학습 forward + backward 를 한 번 돌렸다: 손실 유한, `sga_rel` 0.1214, 어댑터의 모든 파라미터가 gradient 를 받는다.
- GPU 실행은 확인하지 못했다.

## 2026-12-21 기동 동의와 요청

- user 동의(이 세션에 직접, 2026-12-21 저녁): "응 그렇게 진행해줘". 물은 내용 = 팔 A · 팔 B · 여지 확인 런을 순서대로 기동하도록 monitoring 세션에 요청하는 것, drone-demo 디스크 정리(NAS 사본 `ckpt_diag` 22G 삭제, 12월 학습 출력 폴더의 최고 체크포인트를 NAS 로 옮긴 뒤 나머지 삭제).
- lab-plan 상태 idea → queued. manager 에 기동 요청: 수신함 `20261221-175945-launch_request-bd2d741a`.
- 자리: 요청 시점(17:48 ~ 17:51 조회)에 빈 GPU 가 없었다. drone-demo 에서 값 교환 판(DRN-261217-01) 강건 평가(user 요청 수치, 끊지 않음)와 analysis 의 출처 무게 통계가 끝난 뒤 팔 A → 팔 B → 여지 확인 순서로 잇는다. amphibious-demo 가 먼저 비고 디스크가 확보되면 여지 확인은 그쪽에서 병렬로 돌린다.
- drone-demo 디스크 여유는 요청 시점에 660MB 였다. 기동 전에 위 정리가 필요하다.
- 순서 변경(user 직접 답, 같은 날 저녁 "팔 A 먼저 돌리도록 요청해줘"): drone-demo 에서 값 교환 판 MUSES 화소 무작위 지움 평가가 끝나면(12-22 00시 무렵) 팔 A 를 먼저 돌리고, DELIVER 공개 벤치 키트(약 13시간)는 팔 A 뒤로 미룬다. 순서 = 팔 A → DELIVER 공개 벤치 키트 → 팔 B → 여지 확인. manager 요청 `20261221-180528-request-5cb722ee`. 앞 줄의 "강건 평가와 출처 무게 통계가 끝난 뒤"는 이 줄로 대체한다.

## 2026-12-22 기동 확인 (이 구현의 첫 GPU 실행)

- drone-demo GPU0(RTX 5090), 새 체크아웃 `sgaRel_20261221/repo`(develop 4a50f67 의 git archive, manager 가 md5 대조), 체인 `dd_relArms.sh`. 학습 시작 12-22 00:37:43.
- 로그 확인(01:41 조회, 원자료는 sonnet 에이전트가 읽어 옴, 판독은 이 세션): `Found 1500 train images`, `[SGA] … params=2,087,100 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True exchange=reliability res_gate=none rel_head=private rel_target=featdist rel_sup_w=0.2 rel_detach=True restore_w=0.0`, `total_trainable=76,049,945`, `backbone=vit_large_patch16_dinov3`, `falling back` 없음. CPU 확인값과 같다.
- `[SGA-REL]`: first step rel=0.0555, epoch 1 ~ 5 = 0.0432 · 0.0344 · 0.0273 · 0.0268 · 0.0230(가중 0.2 가 곱해진 값). restore 는 0.0000(팔 A 는 복원 감독 없음).
- 속도 2.05 ~ 2.17 it/s, epoch 하나에 약 11분 22초(40 epoch 약 7시간 35분, 학습 종료 08시 10분 무렵 추정). GPU 메모리 26.0GB · 사용률 82%. NaN · Traceback · Error 0건. 첫 검증(epoch 5) 통과: 학습기 val mIoU 64.31(중간 epoch 값이라 판정에 쓰지 않는다).
- epoch 5 조기 점검(`sga_rel_stats` 30장)의 산출물은 01:41 에 아직 없었다.

## 2026-12-22 통계 도구 사전 실행과 보강

- `tools/sga_rel_stats.py` 는 실제 데이터로 돌린 적이 없어, 로컬 MUSES(val 2장, 평가 크기 256×448, ViT-L 무작위 가중치, CPU)로 9개 조건을 끝까지 돌려 확인했다(종료 코드 0, `rel_stats.json` · `rel_stats.md` 생성, M1 ~ M4 에 필요한 키 존재).
- 보강(코딩 워커 작성, 이 세션 검수): 출력에 학습된 스칼라(`rel_sharp`, `rel_self_bias`, `alpha`)와 지점별 로짓 평균 · 포화 비율(ρ ≥ 6, ρ ≤ −6)을 더했다. 기존 키의 값은 변경 전과 같다(같은 입력으로 대조). 까닭: 값 교환 판의 출처 무게가 고정 배선으로 수렴했다는 측정(`tasks/DRN-261217-01/analysis_route.md`)과 analysis 의 상한 · 포화 지적. 새 팔에서 고정 배분으로 되돌아가는 길은 `rel_sharp` 가 0 으로 가거나 `rel_self_bias` 가 커지는 경우다.
- 보강한 도구의 md5 = d987ef8ee4498c511e0c45b8d2ff9841. 학습은 이 도구를 쓰지 않으므로 평가 묶음 전에 파일만 바꾸면 된다.
