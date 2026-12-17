append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-10 | 구현(워커 labcode 작성) + 검수(세션 "mmsam \| manuscript discussion") | `semseg/models/reliadino/sga.py` · `encoder.py` · `hires_adapter.py` · `model.py` · `tools/smoke_sga.py` · `tools/module_ablation.py` | 아래 "2026-12-10 검수 기록" |

## 2026-12-10 검수 기록 (작성자 = 워커, 검수 = 작성자가 아닌 세션)

검수에서 고친 것 세 건:

- `sga.py` 의 센서 무게 합성곱(`fold.sel`)에서 bias 를 없앴다. 센서 공유 합성곱의 bias 는 모든 센서의 점수에 같은 값을 더해 센서 축 softmax 에서 상쇄되므로 gradient 가 항상 0 이다(스모크의 gradient 항목이 잡았다).
- `encoder.py` 의 `set_sga_guidance` 가 안내를 해제할 때도 분석용 기록을 지워, forward 가 끝난 뒤 센서 무게를 읽을 수 없었다. 새 안내를 심을 때만 지우게 했다(스모크의 stash 항목이 잡았다).
- `encoder.py` 의 `set_grad_checkpointing` 에 어댑터가 붙은 경우의 거부를 추가했다. hook 이 읽는 stem 안내는 forward 동안만 유효해서 checkpoint 의 backward 재계산과 맞지 않는다(ISSUE-027 과 같은 부류. 지금 config 는 센서가 넷이라 기존 가드로 이미 꺼져 있다).

검수에서 추가한 것: `tools/module_ablation.py` 의 `sga_off` 토글(어댑터를 떼고 stem 안내 준비도 끈다). 어댑터가 붙은 모델에만 등록된다.

렌즈별 확인(프로젝트 검수 파이프라인의 7종):

1. gradient 가 닿지 않는 결선: 모드별 모든 어댑터 파라미터의 gradient 가 0 이 아님(`tools/smoke_sga.py` 5번). 곁가지 안내를 쓰는 모드는 stem 에도 gradient 가 가고, 자기 특징 모드는 stem 에 가지 않는다.
2. 죽은 디스패치: config 세 개의 `[SGA]` 로그 줄이 팔과 일치하고 파라미터 수가 팔마다 다르다. DINOv3 백본 클래스(timm Eva, prefix 토큰 5개)에서 hook 의 반환값이 블록 출력을 실제로 바꾼다(되돌리는 투영 0 → 차이 0, 임의값 → 달라짐).
3. 데이터 상수: 새 로더 없음. stem 입력은 기존 고해상 경로 호출부와 같은 텐서(`model.py` 의 `_encode_all(x)` 와 `self.hires(x, …, prior=…)`).
4. 부호·방향: 오프셋 18채널 + 변조 9채널, 변조 = 2·sigmoid(초기 1). 오프셋 0 에서 보통의 3×3 합성곱과 같은 출력(차이 0).
5. config 키와 builder: `MODEL.SGA.{ENABLE,GUIDE,PASS,PLACEMENT,DIM,STRUCT_DIM}` ↔ `build_reliadino` 의 `sga.get(…)`. 파생 config 여섯 개는 `MODEL.SGA` 와 SAVE_DIR 외의 키가 기준과 같다(파생 스크립트의 assert).
6. 보조 loss: 새 loss 없음.
7. DDP · 저장: 모드별로 쓰지 않는 파라미터를 만들지 않는다. 체크포인트는 전체 state_dict 를 저장한다(`encoder.sga.*` 포함). 새 파라미터는 백본이 아닌 일반 학습률 그룹에 들어간다. CMLC(센서를 배치로 합치는 경로)와는 init 에서 배타.

실행한 확인(모두 CPU):

- `tools/smoke_sga.py` 10항목 통과: 꺼짐 등가, 켠 직후 등가(4 조합 × 2 위치), 되돌리는 투영에 값을 넣으면 달라짐, 오프셋 0 등가, gradient, 센서 사이로 값이 새지 않음, stem 재사용 등가, 분석 기록, patch14 백본, bf16 autocast.
- 기존 스모크 3종(`smoke_hires_sensor_select.py` · `smoke_hires_modals.py` · `smoke_hires_adapter.py`) 통과.
- 실제 config(시드 821, 256 크롭으로 줄임) 학습 루프 4건(기준 · S · P · V) 16 ~ 31 step: 오류 없음, loss 유한, 학습 파라미터 수가 어댑터 몫만큼만 증가.
- 같은 시드로 만든 기준과 세 팔: 공유 키 837개의 초기값이 모두 같고 초기 출력이 같다(평가 모드 · 학습 모드 모두 차이 0).
- `sga_off` 토글: 끈 상태 = 같은 시드의 기준 모델(차이 0), 복원 = 켠 상태(차이 0).

확인하지 못한 것: GPU 와 bf16 에서의 실행, 학습 속도에 미치는 영향, 메모리 증가량.

## 2026-12-10 기제 측정 도구 (작성자 = 워커 labcode, 검수 = 세션 "mmsam | manuscript discussion")

- `tools/probe_sensor_reliance.py`: 센서 하나를 0 으로 채우거나 부분 결측(r)시킨 입력에서 (1) 모델 안의 센서 무게(이 항목의 어댑터 `encoder.sga._last_sel`, 고해상 경로의 `hires._last_stem_sel` · `_last_tap_attn`)가 정상 입력 대비 얼마로 변하는지와 (2) 한 센서의 손상이 다른 센서의 백본 마지막 특징으로 새는 정도(상대 L2, 센서 × 센서 행렬)를 잰다. 손상 주입은 `tools/missing_modality_eval.py` 의 `zero_fill` · `rmm_degrade` 를 그대로 쓴다. DRN-261210-01(고해상 경로의 센서 선택)의 기제 측정에도 같은 도구를 쓴다.
- `tools/smoke_probe_sensor_reliance.py`: 가짜 모델로 누적 · 파생 계산과 측정 불가 처리를 확인한다(28개 체크 통과).
- 실제 모델 확인(CPU, 256 크롭, 무작위 가중치에 0 초기화 부품만 임의값, 이미지 3장): 기준 · P · 센서 선택 모델은 다른 센서로의 누출이 정확히 0, S · V 는 0 보다 크다. 인코더 호출 수는 모든 조건에서 센서 수(4), 센서 무게의 센서 축 합은 1, 체크포인트는 `missing=0 unexpected=0` 으로 읽힌다. 값 자체는 무작위 가중치라 뜻이 없고 도구의 동작만 확인한 것이다.
- 확인하지 못한 것: GPU 에서의 실행, 1024 입력에서의 메모리.
- 실행 예: `PYTHONPATH=semseg/models/sam2:. python tools/probe_sensor_reliance.py --cfg <평가 config> --model_path <val-best ckpt> --out <폴더> --split test --max-imgs 200 --rmm-ratio 0.5`. 출력은 `probe_sensor_reliance.json` 과 `summary.md`.

## 2026-12-11 제안 요소의 범위 확인 (기록 = 세션 "mmsam | manuscript discussion")

- user 가 monitoring 세션에 "위치별 센서 선택과 stem 볼 자리를 정하는 어댑터구조+ 디포머블 컨볼루션 이 포함된 어댑터가 논문 제안요소 하기로 했던거 아니엇나? 디스커션 세션이랑 얘기해서 확실히해줘"라고 물었다(monitoring 이 전한 원문).
- 이 세션의 답: 세 가지는 이 항목의 S 팔 한 모델에 모두 들어 있다. 위치별 센서 선택은 구조 특징의 센서 무게(`encoder.sga.fold.sel`)이고 볼 자리를 정하는 데만 쓰인다. DRN-261210-01(`HIRES_ADAPTER.SENSOR_SELECT both`: 고해상 경로가 디코더로 내보내는 값의 선택)은 다른 실험이고 S 팔 config 에서는 꺼져 있다. 근거 = inbox note 20261211-173415-note-49c381fe.
- user 의 답(monitoring 이 전한 원문): "우선 가 로 하는게 목표야". 여기서 (가) = S 팔 안의 선택으로 충분하다는 선택지다. S 팔 config 는 그대로 두고, DRN-261210-01 과 합친 학습은 올리지 않는다. 계획(plan.md)의 팔과 사전 기준은 바뀌지 않는다.
- 합친 설정(`MODEL.SGA` S + `SENSOR_SELECT both`)은 CPU 에서 생성과 forward · backward 가 도는 것만 확인했다(ViT-B, 초기 출력이 센서 선택만 켠 모델과 같음). 학습 루프와 GPU 는 미확인.

## 2026-12-15 어댑터를 거는 센서를 고르는 옵션 `MODEL.SGA.APPLY_MODALS` (작성 = 워커 labcode, 검수 = 세션 "mmsam | manuscript discussion")

- 계기: MUSES 4센서 ViT-L s2 에서 전 센서 S 팔이 같은 시드 단일 패스보다 정상 입력에서 낮다(manager 보고: 공식 val 81.33 대 82.06, test 79.381 대 80.201, 결측 15조합은 66.39 대 64.67 로 높음). RGB 만 남긴 조합에서 이미 −0.47 이고 융합의 혼합 스칼라는 그대로라서(manager 확인), 원인이 RGB 흐름에 건 어댑터인지 가르는 실험(E1)이 필요하다. 검토 전문 = inbox note 20261215-154342-note-7e7432d4.
- 옵션: `MODEL.SGA.APPLY_MODALS`(센서 이름 리스트, 없으면 전 센서). 구조 특징 S 는 전 센서 stem 그대로이고, 잔차를 더하는 센서만 고른다. 걸지 않는 센서에는 어댑터 파라미터를 만들지 않는다. `[SGA]` 로그 줄 끝에 ` apply=<센서 이름>` 이 붙는다.
- 분석 토글: `tools/module_ablation.py` 에 `sga_off_<센서>`(그 센서만 끔)와 `sga_off_aux`(첫 센서를 뺀 전부를 끔). 인코더의 `_sga_skip_modal` 집합으로 동작한다.
- 확인(모두 CPU): `tools/smoke_sga.py` 14항목 통과(신규 4항목: 기본값 등가, 일부 센서만, 실행 중 건너뛰기, side_private + 일부 센서), 기존 스모크 4종과 평가 하네스 가드 통과. 옵션을 쓰지 않으면 변경 전 코드와 state_dict 가 값까지 같다(세 팔과 기준 모델의 해시 대조). RGB 를 뺀 모델은 같은 시드 기준과 초기 가중치 · 초기 출력이 같고, 0 초기화 부품에 임의값을 넣어도 RGB 흐름의 인코더 출력이 기준과 정확히 같다. 학습 모드 forward · backward 에서 어댑터 파라미터 126개 모두 gradient 가 0 이 아니다.
- 파라미터 수: ViT-B 는 전 센서 1,103,200 → RGB 제외 896,992, ViT-L(MUSES 4센서)은 1,377,632 → 1,102,816. MUSES 설정의 `total_trainable` 은 75,340,477 → 75,065,661.
- E1 설정 초안(미등록): `configs/b200-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaAuxL_s2_768.yaml`. 전 센서판과 yaml 차이는 `MODEL.SGA.APPLY_MODALS` 와 `SAVE_DIR` 뿐이다. 경로는 B200 기준이라 배치할 서버에 맞게 파생해야 한다.
- 확인하지 못한 것: GPU 에서의 실행. CPU 학습 루프는 작업 머신의 부하로 제한 시간 안에 첫 step 을 넘기지 못해 다시 돌리는 중이다(모델 생성 로그와 한 step 의 forward · backward 는 확인).
- 추가(2026-12-15, 같은 날 뒤): CPU 학습 루프를 제한 시간을 늘려 다시 돌렸다. RGB 를 뺀 설정(DELIVER ViT-B, 256 크롭, `APPLY_MODALS: [depth, event, lidar]`)으로 13 step 을 오류 없이 지났고 loss 는 14.09 → 14.24 로 유한하다. 로그의 `[SGA] … params=896,992 apply=depth,event,lidar` 와 `total_trainable=53,463,359` 는 예상값과 같다. GPU 실행은 여전히 미확인이다.

## 2026-12-16 삽입 지점별 분석 토글 (작성 = 워커 glmcode, 검수 = 세션 "mmsam | manuscript discussion")

- 계기: MUSES 에서 RGB 흐름의 어댑터를 빼도 정상 입력 손실이 그대로였다(DRN-261215-02 공식 val 81.35, 전 센서 S 81.33, 단일 패스 82.06, manager 보고). 손실이 네 삽입 지점 가운데 어디에서 생기는지 학습 없이 보려는 것이다. user 지시(2026-12-16): "지점별 확인 코드 준비하고 monitoring에 보내줘".
- 추가한 것: 인코더의 실행 중 건너뛰기 집합 `_sga_skip_point`(삽입 지점의 슬롯 인덱스), `tools/module_ablation.py` 의 토글 `sga_off_p0` … `sga_off_p3`(그 지점 하나만 끔)과 `sga_off_mid`(마지막 지점만 남기고 나머지를 끔). 지점 0 ~ 3 은 ViT-L 의 블록 6 · 12 · 18 · 24, ViT-B 의 블록 3 · 6 · 9 · 12 뒤다. 학습에 쓰는 옵션이 아니고 파라미터와 state_dict 는 바뀌지 않는다.
- 확인(모두 CPU): `tools/smoke_sga.py` 15항목 통과(신규: 실행 중 지점 건너뛰기), 평가 하네스 가드 통과, 세 팔과 기준 모델의 state_dict 해시가 변경 전과 같다. 실제 모델(ViT-B)에서 다섯 토글이 등록되고, 네 지점을 모두 건너뛰면 인코더 출력과 최종 로짓이 어댑터 없는 기준 모델과 정확히 같으며, 토글마다 복원 뒤 켠 상태로 정확히 돌아온다.
- 읽는 법: 함께 학습된 모델이라 지점 하나를 끄면 보통 점수가 내려간다. 껐는데도 센서가 모두 있는 입력의 점수가 오를 때만 그 지점이 손실을 만든다는 근거가 된다.

- 2026-12-16: 삽입 지점마다 한 벌이던 오프셋 · 변조 머리를 센서별로 두는 옵션(`OFFSET_HEAD`)과 머리 입력에 센서 무게(`GUIDE_WEIGHTS`) · 센서별 국소 대비(`GUIDE_CONTRAST`)를 이어 붙이는 옵션을 추가했다. 설계 근거 · 검수 기록 · 등록은 `tasks/DRN-261216-02/`(plan.md 3 · 6절, log.md)에 있다. 기본 설정의 동작과 state_dict 는 변경 전과 같다.

- 2026-12-17: 대조 팔 첫 시드(20260821)의 legal v2 값이 왔다(manager 보고). P 팔(SelfB) test 54.89 · val 64.65, S-전용 팔(PrivB, DRN-261214-01) test 56.26 · val 66.82. 같은 시드의 S 팔 55.76 · 66.46, 단일 패스 54.88 · 64.20. 네 판의 표 · 원본 경로 · 읽기는 `tasks/DRN-261214-01/log.md`(두 대조 팔의 값은 NAS 보관본에서 다시 확인). 둘째 시드와 강건 축 전에는 판정하지 않는다.
