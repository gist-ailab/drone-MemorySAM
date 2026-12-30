# DRN-261230-01 구현 지시 — SPARSE_SPLAT 의 센서별 설정

배경 한 줄: `SparseSplat` 층(`semseg/models/reliadino/sparse_splat.py`)을 LiDAR 말고 event 에도 건다. event 에는 거리 채널이 없어 "가까운 점 우선" 항을 쓸 수 없다. 그래서 센서마다 창 크기 · 거리 채널의 유무 · β 초기값을 따로 줄 수 있어야 한다.

## 0. 규칙

- 하위 에이전트를 띄우지 말 것. git commit · push · stash 를 하지 말 것.
- 고칠 파일은 넷뿐이다: `semseg/models/reliadino/sparse_splat.py`, `semseg/models/reliadino/model.py`(SPARSE-SPLAT 생성 블록만), `train_reliadino.py`(SPARSE-SPLAT 로그 블록만), `tools/smoke_sparse_splat.py`. 그 밖의 파일(데이터 로더, val.py, encoder.py, hires_adapter.py, depth_tokens.py 등)은 고치지 않는다.
- **기존 설정(스칼라 값)에서는 파라미터의 이름 · 모양 · 초기값 · 생성 순서가 지금과 완전히 같아야 한다.** 이미 학습된 체크포인트(키 `sparse_splat.log_beta.1`, `sparse_splat.kernel_logit.1`, `sparse_splat.score.1.0.weight` 등)가 그대로 읽혀야 한다.
- 코드에 고정 경로를 넣지 않는다. 임시 파일은 `tempfile.mkdtemp`.
- 이 PC 는 부하가 높다. 스모크는 CPU 2스레드에서 120초 안에 끝나야 한다. ViT-L 전체 모델을 만들지 않는다(지금 스모크가 쓰는 작은 모델 구성을 그대로 쓴다).
- 실행 환경: `conda activate MMSS_SAM`, `HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=semseg/models/sam2:.`

## 1. `sparse_splat.py`

- `__init__(self, modal_indices, kernel=5, key_ch=0, beta_init=300.0, learn=True, beta_max=1200.0)` 의 `kernel` · `key_ch` · `beta_init` 은 스칼라(모든 센서 공통, 지금과 같은 뜻) 또는 `{센서 인덱스(int): 값}` dict 를 받는다. dict 에 없는 센서는 기본값(kernel 5, key_ch 0, beta_init 300.0)을 쓴다.
- `key_ch` 의 값은 0~2 또는 `None`. `None` 인 센서는 거리 항이 없다.
  - `learn=True` 여도 그 센서의 `log_beta` 를 만들지 않는다. logit = `score(x)` 뿐이다.
  - `learn=False` 면 logit = 0 → 창 안 유효 점의 균일 평균.
- forward 는 센서마다 자기 K · key 로 계산한다. 나머지 계산(autocast 끔, float64, clamp, where)은 그대로 둔다.
- 센서별 값은 `self.kernels` · `self.key_chs` · `self.beta_inits`(각각 `{int: 값}`)에 둔다. 기존 속성 `self.kernel` · `self.key_ch` · `self.beta_init` 은 스칼라 설정일 때 그 값, dict 설정일 때 `None` 으로 남긴다(다른 코드가 읽을 수 있으므로 지우지 않는다).
- `stats()`: 센서별 dict. `key_ch` 가 `None` 인 센서는 `'beta': None`. `learn=False` 일 때의 반환은 지금처럼 `{'beta': beta_init}`(스칼라 설정) 또는 센서별 `{i: {'beta': 값 또는 None}}`(dict 설정).
- 머리말 docstring 에 센서별 설정과 `key_ch None` 의 뜻을 한 문단 더한다.

## 2. `model.py` (SPARSE-SPLAT 생성 블록만)

- `KERNEL` · `KEY_CH` · `BETA_INIT` 이 스칼라 또는 `{센서 이름: 값}` dict 다. dict 의 이름이 `MODALS` 에 없으면 ValueError. 이름을 인덱스로 바꿔 `SparseSplat` 에 넘긴다. 스칼라면 지금처럼 그대로 넘긴다.
- `KEY_CH` 의 값은 0~2 또는 null(yaml `null` → `None`).
- rank0 로그 줄에 센서별 값을 찍는다. 예: `[SPARSE-SPLAT] modals=['lidar', 'event'] kernel={'lidar': 5, 'event': 3} key_ch={'lidar': 0, 'event': None} beta_init={'lidar': 300.0} learn=True apply=both params=…`. 스칼라 설정이면 지금 형식 그대로.

## 3. `train_reliadino.py` (SPARSE-SPLAT 로그 블록만)

- `beta` 가 `None` 인 센서는 `beta=none` 으로 찍는다. 나머지 형식은 그대로.

## 4. `tools/smoke_sparse_splat.py` 에 더할 항목 (기존 15항목은 그대로 통과해야 한다)

- M10 스칼라 설정(`SparseSplat([1], kernel=5, beta_init=300.0, learn=True)`)의 state_dict 키 목록이 정확히 `['log_beta.1', 'kernel_logit.1', 'score.1.0.weight', 'score.1.0.bias', 'score.1.2.weight', 'score.1.2.bias']` 이고 모양이 `(1,)`, `(25,)`, `(8,3,1,1)`, `(8,)`, `(1,8,1,1)`, `(1,)` 이다.
- M11 dict 설정(`modal_indices=[1,2]`, `kernel={1:5, 2:3}`, `key_ch={1:0, 2:None}`, `beta_init={1:300.0}`, `learn=False`): 센서 1 의 출력이 단독 층(`[1]`, kernel 5, key 0, beta 300)과 같고, 센서 2 의 출력이 단독 층(`[2]`, kernel 3, key None)과 같다(차 < 1e-6).
- M12 `key_ch None` · `learn=False` → 창 안 유효 점 평균(기준 구현)과 차 < 1e-5. `learn=True` 의 초기 출력도 같다. `log_beta` 에 그 센서의 키가 없다.
- M13 `key_ch None` · `learn=True` 의 기울기: `kernel_logit` 과 점수 가지 마지막 conv 가 유한하고 0 이 아니다.
- W7 모델 배선: `MODALS ['lidar','event']`, `KERNEL {lidar: 5, event: 3}`, `KEY_CH {lidar: 0, event: null}`, `BETA_INIT {lidar: 300.0}` 로 build → state_dict 에 `sparse_splat.log_beta.<lidar 인덱스>` 는 있고 `sparse_splat.log_beta.<event 인덱스>` 는 없다. forward · backward 가 통과한다. dict 에 `MODALS` 밖의 이름이 있으면 ValueError.
- W8 스칼라 설정으로 만든 모델의 state_dict 키가 이 수정 전과 같다(M10 의 키에 `sparse_splat.` 접두어).

## 5. 끝나면 보고할 것

- `python -m py_compile` 결과, 스모크 실행 결과의 마지막 25줄(ALL PASS 여야 한다), `python tools/eval_harness_guard.py --check` 결과 한 줄, 고친 파일과 줄 범위.
- 지시서와 코드가 어긋나 판단이 필요했던 곳.
