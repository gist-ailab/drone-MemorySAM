# DRN-261228-02 구현 지시 — SPARSE_SPLAT (희소 센서의 가까운 점 우선 모으기, 모델 안의 학습 층)

배경 한 줄: LiDAR 지도에서 "창 안에 점이 여럿이면 가까운 점을 남긴다"는 손 규칙이 4센서 점수를 올렸다. 그 연산을 데이터 전처리가 아니라 모델 안의 학습 층으로 옮긴다. 층은 센서 지도 (B,3,H,W) 를 받아 같은 크기의 지도를 돌려주고, 그 지도가 동결 patch embedding 과 고해상 stem 에 들어간다.

## 0. 규칙

- 하위 에이전트를 띄우지 말 것. git commit · push · stash 를 하지 말 것(검수 뒤 method 세션이 한다).
- 고치면 안 되는 파일: `val.py`, `tools/eval_muses_official.py`, `semseg/metrics.py`, `semseg/datasets/deliver.py` · `muses.py` · `mcubes.py`, `configs/eval/yeon-deliver_*`, `semseg/models/reliadino/encoder.py`, `semseg/models/reliadino/hires_adapter.py`, `semseg/models/reliadino/sparse_inject.py`.
- 다른 세션이 같은 시간에 `model.py` 를 고친다. `model.py` 수정은 아래 2절의 네 곳으로만 하고, 주변 줄의 공백 · 순서를 바꾸지 않는다.
- 코드에 고정 경로(`/home/…`, `/mnt/…`, `/tmp/…`)를 넣지 않는다. 임시 파일이 필요하면 `tempfile.mkdtemp`.
- 이 PC 는 부하가 높다. 스모크는 CPU 2스레드(`torch.set_num_threads(2)`)에서 90초 안에 끝나야 한다. ViT-L 전체 모델을 CPU 에서 만들지 않는다. 작은 모델은 `tools/smoke_sparse_inject.py` 의 `_build(cfg)` 와 그 cfg(백본 `vit_tiny_patch16_224`, pretrained False)를 따른다.
- 실행 환경: `source /home/jemo/anaconda3/etc/profile.d/conda.sh; conda activate MMSS_SAM`, `HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=semseg/models/sam2:.`
- 만들 것: 새 파일 2개(`semseg/models/reliadino/sparse_splat.py`, `tools/smoke_sparse_splat.py`) + `model.py` 네 곳 + `train_reliadino.py` 로그 한 블록. config 파일은 만들지 않는다.

## 1. 새 파일 `semseg/models/reliadino/sparse_splat.py`

`class SparseSplat(nn.Module)`

`__init__(self, modal_indices, kernel=5, key_ch=0, beta_init=300.0, learn=True, beta_max=1200.0)`
- `kernel` 은 1 이상의 홀수가 아니면 ValueError. `beta_init` 은 0 이상. `key_ch` 는 0~2.
- `learn=True`: 센서마다(키 = `str(센서 인덱스)`)
  - `log_beta`: Parameter, shape `(1,)`, 초기값 `log(max(beta_init, 1e-3))`
  - `kernel_logit`: Parameter, shape `(K*K,)`, 0 초기화
  - `score`: `nn.Sequential(nn.Conv2d(3, 8, 1), nn.GELU(), nn.Conv2d(8, 1, 1))`, 마지막 conv 의 weight · bias 를 0 으로 초기화
- `learn=False`: Parameter 와 buffer 를 하나도 만들지 않는다(`state_dict()` 가 비어 있어야 한다. RNG 도 쓰지 않는다). β 는 `beta_init` 상수, 창 가중은 균일, 점수 가지는 없다.

`forward(self, x_list) -> list`
- 입력과 같은 길이의 **새 리스트**를 돌려준다. `modal_indices` 에 없는 센서는 같은 텐서 객체를 그대로 넣는다.
- 대상 센서 `x` (B,3,H,W) 에 대한 계산(autocast 를 끄고 float64 로):

```python
with torch.autocast(device_type=x.device.type, enabled=False):
    x64 = x.double()
    valid = (x64.abs().amax(1, keepdim=True) > 1e-6).double()        # (B,1,H,W) 유효 점
    key = x64[:, key_ch:key_ch + 1]                                   # 가까움 열쇠(거리, 작을수록 가깝다)
    logit = -beta * key                                               # beta = exp(log_beta).clamp(max=beta_max) 또는 상수
    if learn: logit = logit + score(x.float()).double()
    logit = logit.clamp(min=-650.0, max=30.0)
    w = valid * torch.exp(logit)                                      # (B,1,H,W)
    kern = ones(K,K) 또는 exp(kernel_logit - kernel_logit.max()).view(K,K)   # float64, (1,1,K,K)
    num = F.conv2d(w * x64, kern.expand(3, 1, K, K), padding=K // 2, groups=3)
    den = F.conv2d(w, kern, padding=K // 2)
    out = torch.where(den > 1e-290, num / den.clamp_min(1e-300), torch.zeros_like(num))
return out.to(x.dtype)
```

- 성질(스모크로 확인한다): 모두 0 인 입력은 모두 0 인 출력. 점이 하나뿐이면 그 점의 세 채널 값이 K×K 발자국에 그대로 찍히고 밖은 0. β 가 크면 창 안에서 key 가 가장 작은 점의 세 채널 값이 나온다(세 채널 모두 같은 점에서). β=0 이고 창이 균일하면 창 안 유효 점의 평균이다.

`stats(self) -> dict`: 센서 인덱스별로 `{'beta': …, 'kernel_center': 정규화한 창 가중의 가운데 값, 'kernel_min': 정규화한 창 가중의 최솟값, 'score_w_norm': 마지막 conv weight 의 L2}`(모두 python float). `learn=False` 면 `{'beta': beta_init}`.

`num_params(self) -> int`

머리말 docstring 은 `sparse_inject.py` 와 같은 문체(한국어)로 쓴다: 무엇을 하는지, off 계약(모듈 미생성 = byte-동일), `learn=False` 계약(state_dict 에 키 없음).

## 2. `semseg/models/reliadino/model.py` (네 곳만)

(a) `ReliaDINO.__init__` 인자 맨 끝(`sparse_inject` 뒤)에 `sparse_splat: Optional[dict] = None`.

(b) `__init__` 의 맨 끝(SPARSE-INJECT 블록 뒤)에 생성 블록.
- `self.sparse_splat = None`, `self.sparse_splat_apply = 'both'`
- dict 가 오면: `MODALS`(필수, 비어 있으면 ValueError, `DATASET.MODALS` 에 없는 이름 · 'img' 는 ValueError) → 인덱스, `KERNEL`(5), `KEY_CH`(0), `BETA_INIT`(300.0), `LEARN`(True), `APPLY`('both' | 'vit' | 'hires', 그 밖은 ValueError). `APPLY: hires` 인데 `self.hires is None` 이면 ValueError.
- rank0 로그 한 줄: `[SPARSE-SPLAT] modals=… kernel=… key_ch=… beta_init=… learn=… apply=… params=…`
- off(None)면 모듈을 만들지 않는다. 가장 마지막에 생성해서 off · `LEARN false` 일 때 다른 모듈의 초기화 RNG 가 바뀌지 않게 한다.

(c) `ReliaDINO.forward`: `x = self._p44_local_mask(x)` 바로 다음에

```python
x_enc, x_hi = x, x
if self.sparse_splat is not None:
    xs = self.sparse_splat(x)
    if self.sparse_splat_apply == 'both':
        x = xs; x_enc = x_hi = xs
    elif self.sparse_splat_apply == 'vit':
        x_enc = xs
    else:
        x_hi = xs
```

그리고 그 아래의 `self._encode_all(x)` 는 `x_enc` 로, `self.detail(x)` 와 `self.hires(x, …)` 는 `x_hi` 로 바꾼다. 그 밖에 `x` 를 읽는 줄은 그대로 둔다(both 에서는 `x` 가 이미 바뀐 리스트다). `H, W = x[0].shape[-2:]` 는 영향이 없다.

`forward` 말고 `_encode_all(` 이나 `self.hires(` 를 부르는 다른 진입점이 있으면(grep 으로 확인), `self.sparse_splat is not None` 일 때 `NotImplementedError('[SPARSE-SPLAT] 이 진입점은 지원하지 않는다')` 를 내는 가드를 그 진입점 첫 줄에 넣는다.

(d) `build_reliadino`: `sinj = mc.get('SPARSE_INJECT', …)` 옆에 `ssp = mc.get('SPARSE_SPLAT', {}) or {}`, `sparse_inject=…` 전달부 옆에 `sparse_splat=(ssp if ssp.get('ENABLE', False) else None)`.

## 3. `train_reliadino.py`

- epoch 마다 val 결과를 찍는 자리(rank0) 근처에, DDP 를 벗긴 모델에 `sparse_splat` 이 있고 None 이 아니면 한 줄을 찍는다: `[SPARSE-SPLAT] epoch=<E> <센서 인덱스>: beta=… kernel_center=… kernel_min=… score_w_norm=…`. 없으면 아무것도 찍지 않는다. 다른 줄은 건드리지 않는다.
- 옵티마이저 그룹은 `named_parameters` 를 훑어 만든다(1차원 파라미터는 weight decay 0). 새 파라미터가 그룹에 들어가는지만 확인하고 코드는 고치지 않는다.

## 4. 새 파일 `tools/smoke_sparse_splat.py`

CPU · 2스레드 · 90초 이내. 항목마다 `PASS`/`FAIL` 한 줄, 마지막 줄에 `ALL PASS` 또는 실패 목록, 실패 시 exit 1.

모듈 단위
- M1 모두 0 인 입력 → 출력이 정확히 0 (`learn` True · False).
- M2 `learn=False` → `len(state_dict()) == 0`, parameters 없음.
- M3 큰 β(예 5000, `beta_max` 도 함께 올림) · 균일 창: 무작위 희소 지도(유효 5%, key 값이 서로 다르게)에서 brute-force 기준(화소마다 K×K 창의 유효 점 가운데 key 가 최소인 점의 세 채널)과 최대 절댓값 차 < 1e-4. K = 3, 5, 7.
- M4 β=0 · 균일 창 → 창 안 유효 점 평균(기준 구현)과 차 < 1e-5.
- M5 점 하나 → 발자국이 정확히 K×K 이고 값이 그 점과 같다.
- M6 `learn=True` 의 초기 출력과 `learn=False` 의 출력(같은 kernel · beta_init)의 차 < 1e-6.
- M7 기울기: `learn=True` 에서 `(out * 무작위 target).sum()` 의 `log_beta` · `kernel_logit` · 점수 가지 마지막 conv 기울기가 유한하고 0 이 아니다.
- M8 `torch.autocast('cpu', dtype=torch.bfloat16)` 안에서 호출해도 출력 dtype 이 입력과 같고 유한하다.
- M9 대상이 아닌 센서는 같은 텐서 객체(`is`)로 돌아온다.

모델 배선(작은 모델)
- W1 `SPARSE_SPLAT` 없음 → `model.sparse_splat is None`, state_dict 키가 baseline 과 같다.
- W2 `ENABLE + LEARN false` → state_dict 의 키와 값이 같은 시드의 baseline 과 완전히 같다. 희소한 LiDAR 입력에서 forward 출력은 baseline 과 다르다.
- W3 `ENABLE + LEARN true` → 늘어난 키는 `sparse_splat.` 로 시작하는 것뿐이고 나머지 키의 값은 같은 시드의 baseline 과 같다.
- W4 `APPLY` both · vit · hires: encoder 와 hires 가 받는 LiDAR 입력을 hook 이나 감싸기로 잡아서, both 는 둘 다 바뀐 지도, vit 는 encoder 만, hires 는 hires 만 바뀐 지도인지 확인한다. hires 가 꺼진 구성에서 `APPLY: hires` 는 ValueError.
- W5 LiDAR 입력이 모두 0 이면 `SPARSE_SPLAT`(LEARN false)을 켠 모델과 끈 모델의 forward 출력이 같다.
- W6 학습 한 스텝: `loss.backward()` 뒤 `sparse_splat` 파라미터의 기울기가 유한하다.

W 항목을 만들 수 없으면 건너뛰지 말고 이유를 출력에 적고 FAIL 로 표시한다.

## 5. 끝나면 보고할 것

- `python -m py_compile` 로 고친 파일 확인.
- 스모크 실행 결과의 마지막 20줄.
- `python tools/eval_harness_guard.py --check` 결과 한 줄.
- 고친 파일 목록과 `model.py` · `train_reliadino.py` 에서 고친 줄 범위.
