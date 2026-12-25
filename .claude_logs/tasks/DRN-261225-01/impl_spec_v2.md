# DRN-261225-01 구현 지시문 2 (워커용): 다시 읽기 도구를 고친다

배경: 참고값 측정에서 2층 분류기 읽기가 정보 없는 대조에서 −1.81 을 냈다. 손실은 드문 클래스(rider · bus)에 몰려 있고, val 250장은 녹화 41개에서 나온 비슷한 장면들이라 유연한 분류기가 덧붙인 입력을 장면 표지로 삼아 외운다. 읽기 방식을 "기준 logits 를 고정하고 작은 보정만 학습"으로 바꾸고, 겹을 녹화 단위로, 대조 짝을 다른 녹화에서 고르게 한다.

프로토타입: `ref/calib_readers_prototype.py`(메인 세션이 실제 자료로 보정에 쓰는 스크립트). 읽기 방식 · 겹 · 대조 · 부트스트랩의 계산은 이 파일과 같아야 한다. 먼저 이 파일과 `tools/stack_complement.py`, `tools/sparse_standalone_common.py` 를 읽어라.

## 0. 규칙
- 고칠 파일: `tools/sparse_standalone_common.py`, `tools/stack_complement.py`, `tools/smoke_sparse_standalone.py`, `scripts/runs/run_sparse_standalone.sh`. 다른 파일은 건드리지 않는다.
- 하위 에이전트 금지, GPU 금지. CPU 는 `torch.set_num_threads(2)`, 확인 명령 하나는 60초 안. 임시 파일은 `/home/jemo/.claude/jobs/f00bac8d/tmp/worker/`. 커밋 · push 금지.

## 1. `tools/sparse_standalone_common.py`
- `rec_of(path)`: 파일 이름에서 `REC\d+` 를 읽는다. 없으면 예외.
- `make_folds(files, k=5, seed=0, by='image')`: `by='rec'` 이면 조건 칸마다 그 칸의 녹화를 이름 순으로 정렬해 `random.Random(seed)` 로 섞고 `j % k` 를 녹화에 배정한다(이미 배정된 녹화는 그대로). 한 녹화의 영상은 모두 같은 겹이다. `by='image'` 는 지금 동작 그대로.
- `null_partner(files, seed=0, mode='same_cell')`: `mode='other_rec'` 이면 같은 조건 칸의 다른 녹화에서(없으면 같은 낮 · 밤의 다른 녹화에서) `random.Random(seed)` 하나로 영상 순서대로 하나씩 뽑는다. `mode='same_cell'` 은 지금 동작 그대로.
- `paired_boot(conf_a, conf_b, nb=400, seed=0)`: 묶음(녹화)별 혼동 행렬 두 개 `(G,19,19)` 를 받아, 묶음을 복원 추출해 `mIoU(a) − mIoU(b)` 를 nb 번 계산하고 `(표준편차, 5%, 95%)` 를 돌려준다(`np.random.default_rng(seed)`).

## 2. `tools/stack_complement.py`
추론(자료 모으기)과 읽기를 나눈다.
- 추가 모델에서 쓰는 것은 **클래스 logits 19개뿐**이다(standalone 의 `feat` 는 더 이상 쓰지 않는다). `gather_extra` 는 영상별 격자의 logits `(G,19)` 만 돌려준다.
- `--dump <npz>`: 지금 형식 그대로(키 base · y · nv · valid_pos · files · fold · cell · partner · side · px_stride · full_<이름>). `--gather-only` 유지.
- `--from-dump <npz>`: 모델을 읽지 않고 npz 에서 자료를 읽어 읽기만 한다(`--base-cfg` · `--base-ckpt` · `--root` 는 이때 필요 없다. argparse 의 required 를 풀고 직접 검사하라). `--extra` 가 없으면 npz 의 `full_*` 전부, 있으면 `--extra <이름>` 으로 고른다(이때는 `=` 뒤가 없어도 된다).
- `--readers`: 쉼표 목록, 선택지 `one,cls,gate,lin,mlpres,mlp`, 기본 `one,cls,gate,lin`.
  - `one`: `out = B + a * z(E)` (a 스칼라 1개) / `cls`: `out_c = B_c + a_c * z(E)_c` / `gate`: 프로토타입과 같은 식(19 + 2) / `lin`: `out = B + z(E) W^T + b` / `mlpres`: `out = B + MLP([z(B), z(E)])`, 마지막 층 0 초기화 / `mlp`: `out = MLP([z(B), z(E)])`(지금 방식. 자기 기준 변형 `base` 를 따로 학습).
  - `z(·)` 는 학습 겹의 평균 · 표준편차(하한 1e-4). B 는 표준화하지 않고 그대로 더한다(오프셋).
  - 학습 설정은 프로토타입과 같다: `one · cls · gate · lin` 은 AdamW(lr 0.05, wd `--wd` 기본 1e-2) 300 step · 배치 16384, `mlpres · mlp` 는 AdamW(1e-3) `--steps`(기본 1500) · `--batch`(기본 16384). 학습 화소는 겹마다 `--train-px`(기본 400000, 0 이면 전부)개를 무작위로 뽑는다.
- `--fold-by {image,rec}` 기본 `rec`. `--null {same_cell,other_rec,shuffled}` 기본 `other_rec`. `shuffled` 는 `other_rec` 짝의 출력을 그 영상의 유효 위치 안에서 섞어 붙인다(프로토타입 `extra_px`).
- 변형: 읽기 방식마다 추가 모델마다 `<이름>`(같은 영상) · `<이름>@null`. `mlp` · `mlpres` 는 `base`(추가 없음)도 잰다.
- 점수: 전체 · 낮 · 밤 mIoU(시드 평균 · 표준편차), 조건 8칸, 클래스별. 기준값은 다시 읽지 않은 원래 argmax(`raw`)다. 변형마다 `delta_raw`(raw 대비 전체 · 낮 · 밤)와 `boot`(시드 0 의 예측으로 녹화 단위 짝 부트스트랩, `paired_boot`)를 낸다. 추가 모델마다 `delta_vs_null`(같은 영상 − 대조). `mlp` 는 `delta_base`(자기 base 대비)도 낸다.
- 지금 있는 `raw_argmax_miou` · `complement`(기준이 틀린 화소 중 추가 모델이 맞힌 비율 등)는 유지한다.
- JSON: `{'meta': {n_images, px, fold_by, null, readers, seeds, train_px, wd, side, px_stride}, 'raw': {...}, 'readers': {<읽기>: {'variants': {...}, 'delta_raw': {...}, 'delta_vs_null': {...}}}, 'raw_argmax_miou': {...}, 'complement': {...}}`. 변형 하나가 끝날 때마다 한 줄 출력하고 JSON · md 를 덮어쓴다. md 는 읽기 방식마다 표 하나(변형 · mIoU · raw 대비 전체/낮/밤 · 부트스트랩 5% ~ 95% · 대조를 뺀 값).
- 결정성: 같은 인자면 같은 결과가 나오게 겹 · 짝 · 화소 추출 · 초기값의 시드를 고정한다.

## 3. `tools/smoke_sparse_standalone.py`
- S6 에 `make_folds(by='rec')`(같은 녹화는 같은 겹, 조건별 겹 균형은 녹화 수 기준 1 이내)와 `null_partner(mode='other_rec')`(자기 녹화가 아니다)를 더한다. 가짜 경로에 `REC0001` 같은 녹화 이름을 넣어라(조건 칸마다 녹화 5 ~ 6개, 녹화마다 영상 5 ~ 7장).
- S7 을 읽기 방식 `one · cls · gate · lin` 각각에 대해 돈다(합성 자료, 기준 정확도 약 0.9, 영상 40 × 화소 400, 녹화 8개, folds 2, seeds 1). 확인: 독립 추가 이득 +2 이상, 정보 없는 추가(다른 녹화의 출력)에서 양의 이득이 +0.3 을 넘지 않는다. `one` 은 정보 없는 추가의 차이가 절댓값 0.3 이하여야 한다. 값은 모두 출력한다.
- S9: 작은 가짜 npz 를 임시 폴더에 만들어 `--from-dump` 로 도구를 서브프로세스로 돌리고 JSON 의 키와 `STACK_DONE` 을 확인한다.
- `paired_boot`: 두 입력이 같으면 (0, 0, 0), 한쪽이 모든 묶음에서 더 좋으면 5% 값이 양수.

## 4. `scripts/runs/run_sparse_standalone.sh`
- 단계 `ref4` · `stack4` · `stackL` 이 각각 `--dump <OUT>/<단계>_dump.npz` 를 함께 넘기게 한다(자료를 남겨 읽기만 다시 돌릴 수 있게). 새 단계 `reread`: `REREAD_DUMP=<npz>` `REREAD_OUT=<json>` 로 `--from-dump` 를 돌린다.

## 5. 보고
- 고친 내용, 데이터 없는 smoke 출력 전체, `python tools/eval_harness_guard.py --check` 출력, 확신이 없는 부분.

## 추가 지시 3 (2026-12-25 18:55, herdr 세션으로 전달한 내용의 요약)

- 읽기 방식을 `wsel` · `mix` · `mixc` · `mlp` 로 바꾼다. 기본값은 `wsel,mix,mixc`.
  - `wsel`: 비중 격자 [0, 0.1, 0.25, 0.5, 1.0, 2.0] 에서 학습 겹의 mIoU 가 가장 높은 w(동률이면 작은 쪽)를 골라 남은 겹에 `argmax(B + w·E)` 를 적용한다. 학습이 없다. 겹마다 고른 w 를 JSON 에 `w_picked` 로 남긴다.
  - `mix`: `s·B + a·E`(s 는 1, a 는 0 에서 시작, 파라미터 2개). `mixc`: `s·B_c + a_c·E_c`(s 1개 + 클래스별 a 19개). 둘 다 AdamW lr 0.05, 300 step, 배치 16384.
  - `mlp`: 옛 2층 분류기 방식(참고용으로만 남긴다).
- `wsel` · `mix` · `mixc` 에서는 추가 logits 를 표준화하지 않는다(클래스별 표준화가 그 모델의 클래스 사전 확률을 지워 같은 구조 다른 시드의 이득도 못 잡았다).
- 먼저 만든 읽기 방식(`one` · `cls` · `gate` · `lin`)은 없앤다.
- smoke 의 S7(읽기 방식별 독립 정보 이득 · 대조) · S9(`--from-dump` 왕복)를 새 읽기 방식에 맞춘다. 실행 묶음의 주석을 새 기본값에 맞춘다.
- 값 대조 기준: `ref/calib_readers_prototype.py` 와 같은 자료 · 같은 인자에서 같은 값.
- 워커가 물은 것 하나: `wsel` 의 비중 선택을 `--train-px` 추출본으로 할지 학습 겹 전체로 할지. 보정 스크립트와 같게 학습 겹 전체로 둔다(참고값이 그 동작에서 나왔다).
