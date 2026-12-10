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
