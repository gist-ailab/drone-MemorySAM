# DRN-261225-01 구현 지시문 (워커용)

설계는 같은 폴더의 `plan.md`, 기준값을 만든 기존 스크립트는 `ref/` 에 있다. 먼저 `ref/enc_diag2.py` 와 `semseg/models/reliadino/sparse_inject.py` 를 읽어라.

## 0. 규칙

- 새 파일만 만든다. 기존 파일은 고치지 않는다(특히 `val.py`, `semseg/datasets/*.py`, `semseg/metrics.py`, `tools/eval_muses_official.py` 는 평가 하네스 가드 대상이다).
- 하위 에이전트를 띄우지 않는다. GPU 를 쓰지 않는다(이 PC 의 GPU 포함). 확인은 CPU 로만 한다.
- 임시 파일은 `/home/jemo/.claude/jobs/f00bac8d/tmp/worker/` 에만 둔다. 저장소 안에 산출물을 남기지 않는다.
- 실행: 저장소 루트에서 `PYTHONPATH=semseg/models/sam2:. /home/jemo/anaconda3/envs/MMSS_SAM/bin/python <파일>`. 로컬 MUSES 는 `/mnt/SSD2/dset/MUSES`.
- CPU 스레드는 4개 이하(`torch.set_num_threads(4)`), 확인 명령 하나는 1분 안팎으로 끝나게 한다.
- 커밋 · push 는 하지 않는다. 끝나면 만든 파일 목록과 실행한 확인의 출력만 보고한다.
- 주석 · docstring 은 주변 코드처럼 한국어로 쓴다. 출력 문자열은 `flush=True`.

## 1. 만들 파일

| 파일 | 내용 |
|---|---|
| `semseg/models/reliadino/sparse_standalone.py` | 단독 학습용 모델 `StandaloneSparseSeg` |
| `tools/sparse_standalone_common.py` | 공통 함수(토큰 라벨, mIoU, 유효 차원, 분류기, 조건 파싱, 겹 나누기) |
| `tools/train_sparse_standalone.py` | 단독 학습 · 평가 |
| `tools/diag_sparse_standalone.py` | 유효 차원 · 토큰 구분력 · 블록 24 토큰에 붙였을 때의 변화 |
| `tools/stack_complement.py` | 다른 모델의 예측에 덧붙여 다시 읽는 교차 측정 |
| `tools/smoke_sparse_standalone.py` | CPU 확인 |

## 2. `StandaloneSparseSeg(arm, num_classes=19, drop_path=0.1)`

`forward(x)` 는 `x = (B,3,H,W)`(H · W 는 16 의 배수) 를 받아 dict 를 돌려준다: `logits`(B,19,H/4,W/4), `feat`(읽기용 특징, 팔마다 다름), `feat16`(B,C16,H/16,W/16).

- `arm='A'`: `enc = _SparseEncoder(32, 256)` 를 `semseg.models.reliadino.sparse_inject` 에서 import 해 그대로 쓴다(복사 금지). `T = enc(x.float(), (H//16, W//16))` 는 `torch.autocast(enabled=False)` 안에서 float32 로 계산한다(`SparseSensorInjector.encode` 와 같은 방식). 머리 = 채널 마지막으로 `LayerNorm(256) → Linear(256,256) → GELU → Linear(256,19)`, 그 logits 를 4배 bilinear(align_corners=False) 로 키워 1/4 격자로 만든다. `feat = feat16 = T`.
- `arm='A_rand'`: A 와 같되 `enc` 의 모든 파라미터를 `requires_grad=False` 로 두고 `train()` 을 불러도 `enc` 는 eval 로 유지한다. 머리만 학습된다.
- `arm='B'`: `timm.create_model('convnext_tiny', pretrained=False, features_only=True, out_indices=(0,1,2), drop_path_rate=drop_path)`. 채널 96 · 192 · 384, stride 4 · 8 · 16. 머리 = 단마다 `Conv2d(c,128,1)` → 1/4 격자로 bilinear → 이어 붙임(384) → `Conv2d(384,128,1) + GELU`(이 출력이 `feat`, 128채널 1/4 격자) → `Conv2d(128,19,1)`. `feat16` = 셋째 단 출력(384채널).
- `arm='C'`: B 와 같되 `timm.create_model('convnext_tiny.dinov3_lvd1689m', pretrained=True, ...)`. 만든 직후 가중치 지문을 확인해 다르면 `RuntimeError` 로 멈춘다: `stem_0.weight` 의 절댓값 합 = 32.4508, `stages_2.blocks.8.conv_dw.weight` 의 절댓값 합 = 94.5314(float64 로 계산, 상대 오차 1e-3 이내). 무작위 초기화면 약 74 · 299 가 나온다. 통과하면 `[PRETRAINED] convnext_tiny.dinov3_lvd1689m fingerprint OK` 를 찍는다. 조용히 무작위 초기화로 학습되는 경로가 없어야 한다.
- 메서드 `param_counts()` → `{'total':…, 'trainable':…, 'encoder':…, 'head':…}`.
- `state_dict` 에서 A 의 인코더 키는 `enc.*` 이고, `SparseSensorInjector(...).encoders['<i>']` 의 키와 이름 · 모양이 같아야 한다(나중에 단독 학습한 인코더를 주입 모듈에 읽어 들일 수 있게).

## 3. `tools/sparse_standalone_common.py`

`ref/enc_diag2.py` 의 계산과 값이 같아야 한다.

- `token_labels(g, h, nc=19)` → `(y, ok)`: 무시 라벨 255 를 nc 로 바꿔 one-hot → `adaptive_avg_pool2d(·, h)` → 다수 클래스 `y`, 무시 비율 0.5 미만 `ok`.
- `miou_from_conf(c)`, `add_conf(c, g, p)`: enc_diag 의 `miou` · `add` 와 같은 식(분모 0 은 1 로).
- `feat_stats(T)`(T = (N,C) 한 영상의 토큰): `(const_share, eff_rank, dead)`. enc_diag2 의 `stat` 줄과 같은 식.
- `fit_probe(Xt, yt, Xv, yv, kind='mlp'|'linear', steps=2000, batch=8192, seeds=2, hidden=512, device=…)` → `(mean, std)` mIoU. z-score(표준편차 하한 1e-4), AdamW(1e-3, wd 1e-2), cosine.
- `cond_of(path)` → `('fog','night')` 처럼 MUSES 경로 `…/<weather>/<day|night>/<파일>` 에서 읽는다. 못 읽으면 예외.
- `make_folds(files, k=5, seed=0)` → 영상별 겹 번호. 조건 8칸마다 파일 이름 순으로 정렬한 뒤 `random.Random(seed)` 로 섞고 `i % k`.
- `null_partner(files, seed=0)` → 영상 i 의 대조 짝(같은 조건 칸 안에서 섞은 순서의 다음 영상, 칸에 영상이 하나면 예외).

## 4. `tools/train_sparse_standalone.py`

인자: `--cfg`(데이터 설정을 읽을 LiDAR 단독 config, 예 `configs/amphibious-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSR_s2_768.yaml`), `--arm {A,A_rand,B,C}`, `--seed`(기본 20260902), `--epochs 40`, `--batch 8`, `--accum 2`, `--lr 3e-4`, `--wd 0.05`, `--warmup-epochs 1`, `--clip 5.0`, `--workers 8`, `--dataset-root`(DATASET.ROOT 만 덮어씀), `--modal lidar`(config 의 MODALS 가 `[modal]` 과 다르면 예외), `--eval-side 1024`, `--eval-every 10`, `--out <폴더>`, `--device cuda|cpu`, `--no-amp`, `--limit-train N`, `--limit-val N`(확인용).

- 데이터: `train_reliadino.py` 395 ~ 424 행과 같은 방식으로 만든다(`get_train_augmentation(cfg['TRAIN']['IMAGE_SIZE'], seg_fill=IGNORE_LABEL, dataset_cfg=…)`, MUSES 면 `proj_dir`). `PHYSAUG.ENABLE` 이 켜져 있으면 예외. 평가는 `get_val_augmentation([side, side], dataset_cfg=…)`, 배치 1.
- 시드: `fix_seeds(seed)`, DataLoader `generator` 와 `worker_init_fn` 을 시드로 고정.
- 손실: `ce_ignore255`(`semseg.models.reliadino.fusion`) 를 라벨 크기로 bilinear 로 키운 logits 에 적용.
- 최적화: AdamW(lr, wd), step 단위 선형 warmup 뒤 cosine(0 까지), `accum` step 마다 갱신(epoch 끝의 남은 기울기는 버린다), 기울기 노름 clip. AMP 는 cuda 일 때만(autocast, GradScaler).
- 평가(`eval-every` epoch 마다와 마지막): val 전체, 라벨 크기로 키운 logits 의 argmax, 19×19 혼동 행렬, mIoU · 클래스별 IoU · 낮 mIoU · 밤 mIoU(`cond_of`).
- 저장: `<out>/last.pth` = `{'state_dict', 'arm', 'seed', 'epoch', 'args', 'dataset_cfg'(config 의 DATASET 전체), 'num_classes'}`, `<out>/metrics.json` = `{arm, seed, params, evals:[{epoch,miou,day,night}], final:{epoch,miou,day,night,per_class}, pretrained_ok}`. 보고에 쓰는 값은 마지막 epoch 이다(val 로 고르지 않는다).
- 로그 첫 줄들: `[STANDALONE] arm=… params total=… trainable=… encoder=… head=…`, `[DATA] train=… val=… modal=… resample=…`. epoch 마다 평균 손실과 걸린 시간.
- 마지막에 `TRAIN_DONE` 을 찍는다.

## 5. `tools/diag_sparse_standalone.py`

`ref/enc_diag2.py` 의 `probe` 갈래를 일반화한다. 인자: `--standalone name=<last.pth>`(여러 번), `--root`, `--side 1024`, `--n-train 100`, `--n-val 100`, `--lidar-cfg` · `--lidar-ckpt`(선택: LiDAR 단독 ReliaDINO 모델. 있으면 블록 6 · 24 토큰을 인코더 끈 상태로 모은다), `--out`, `--device`.

- 표본: 맨 앞에서 `random.seed(0)` 을 한 번 부르고 `random.sample(range(len(train)), n_train)` → `random.sample(range(len(val)), n_val)` 순서로 뽑는다(enc_diag2 와 같은 영상이 뽑혀야 한다).
- 데이터셋은 각 단독 모델의 `dataset_cfg` 로 만든다(모델들의 `dataset_cfg` 가 MODALS · PROJ_DIR · SPARSE_RESAMPLE · SPARSE_KEYS 에서 다르면 예외).
- 모델마다: `feat16` 토큰으로 `feat_stats`(val 영상 평균), 2층 분류기 구분력, 같은 구조의 무작위 초기화 모델(`StandaloneSparseSeg('A' 또는 'B')` 를 `torch.manual_seed(0)` 으로 새로 만든 것)의 `feat16` 구분력.
- 공통 기준: `raw`(`pixel_unshuffle(x,16)`), `pos`(토큰의 정규화 좌표 2개).
- LiDAR 단독 모델이 주어지면: `b6` · `b24` 토큰(인코더 끔)의 2층 · 선형 구분력, `b24 ⊕ feat16` 의 2층 · 선형 구분력(모델마다).
- ReliaDINO 모델 읽기와 토큰 hook 은 enc_diag2 를 따른다(`val.load_model`, `enc._sparse_skip = True`, `enc.backbone.blocks[j-1]` forward hook, 마지막 `(side//16)**2` 토큰). `enc.sparse_inject` 가 없는 체크포인트도 돌아가야 한다.
- 출력 JSON 에 표본 수, 토큰 수, 항목별 `(mean, std)`.

## 6. `tools/stack_complement.py`

기준 모델의 예측만으로 다시 읽은 점수와, 거기에 다른 모델의 출력을 덧붙여 다시 읽은 점수의 차이를 val 안의 교차 검증으로 잰다.

인자: `--base-cfg` `--base-ckpt`(ReliaDINO, `val.load_model`), `--base-sparse-off`(있으면 `enc._sparse_skip=True`), `--extra name=standalone:<last.pth>` 또는 `name=reliadino:<cfg>:<ckpt>[:sparse_off]`(여러 번), `--root`, `--side 1024`, `--px-stride 2`, `--folds 5`, `--seeds 3`, `--steps 3000`, `--batch 16384`, `--limit N`(확인용), `--out`, `--device`.

- 제공자마다 자기 config 의 DATASET 으로 val 데이터셋을 따로 만든다(전처리가 다르다: 4센서 기준 모델은 일반 축소, 단독 인코더는 값 보존 축소). 파일 목록이 같은지 확인하고, 첫 3장의 라벨이 같은지 확인한다.
- 영상마다: 기준 logits → `(side/4, side/4)` 로 bilinear → 격자 `[s//2::s, s//2::s]`(s = px-stride)의 화소만 쓴다. 라벨은 `g[2::4, 2::4]` 를 같은 격자로. 255 가 아닌 화소만 저장(float16).
- 제공자 출력: reliadino 는 logits(19), standalone 은 logits(19) + `feat`(1/4 격자로 bilinear). standalone 에는 그 모델의 `dataset_cfg` 로 만든 LiDAR 텐서를 넣는다.
- 겹: `make_folds`. 겹 · 시드마다 `MLP(in → 256 → 19)`(GELU, AdamW 1e-3 wd 1e-2, cosine, z-score 는 학습 겹 통계)를 학습 겹 화소에서 학습해 남은 겹을 예측하고, 모든 겹의 예측을 모아 혼동 행렬을 만든다(전체 · 낮 · 밤 · 조건 8칸 · 클래스별).
- 변형: `base`(기준 logits 만), `base+<name>`, `base+<name>@null`(`null_partner` 영상의 출력을 붙임).
- 함께 보고: 다시 읽지 않은 원래 argmax 의 mIoU(기준, 각 추가 모델), 기준이 틀린 화소 중 추가 모델이 맞힌 비율과 기준이 맞힌 화소 중 추가 모델이 틀린 비율.
- 메모리: 기준 logits 는 한 번만 모으고, 추가 모델은 하나씩 모아 측정하고 버린다.
- 출력 JSON: 변형별 `{miou:[mean,std], day:…, night:…, cond8:{…}, per_class:{…}}` 와 `delta`(base 대비 전체 · 낮 · 밤), 그리고 같은 내용의 `<out>.md` 표.

## 7. `tools/smoke_sparse_standalone.py` (CPU, 데이터 없이 도는 것이 기본)

- S1 네 팔의 출력 모양(입력 1×3×256×256, 1×3×768×512). C 는 로컬 캐시에 가중치가 있으면 지문 통과를 확인하고, 없으면 `RuntimeError` 또는 timm 의 내려받기 예외가 나는지 확인한다(둘 중 무엇이었는지 출력).
- S2 A 는 한 step 뒤 `enc` 의 가중치가 바뀌고, A_rand 는 바뀌지 않으며 `enc` 파라미터에 기울기가 없다.
- S3 A 의 `enc` state_dict 키 · 모양이 `SparseSensorInjector(1024, [0], [0,1,2]).encoders['0']` 과 같다.
- S4 `feat_stats`: 모든 토큰이 같은 방향이면 유효 차원 1.0 근처, 독립 정규 난수(2304×256)면 150 이상.
- S5 `fit_probe`: 클래스 평균이 다른 합성 특징에서 선형 · 2층 모두 mIoU 90 이상, 라벨과 무관한 난수에서 15 이하.
- S6 겹: 250개 가짜 경로(조건 8칸)로 `make_folds` 가 겹마다 조건별 수가 1 이내로 고르고, `null_partner` 가 자기 자신을 가리키지 않으며 같은 조건 칸을 가리킨다.
- S7 다시 읽기의 핵심 계산(함수로 분리해 합성 자료로 호출): 기준 = 정답에 잡음을 넣은 logits(정확도 약 80%), 추가 = 독립 잡음의 정답 logits → 이득 +2 이상. 추가 = 기준의 사본 → 이득 절댓값 0.3 이하. 대조 짝(@null) → 이득 절댓값 0.3 이하.
- S8 `--root` 가 주어지면: `train_sparse_standalone.py --arm A --device cpu --limit-train 8 --limit-val 4 --epochs 2 --batch 2 --accum 1 --workers 2 --eval-side 512` 를 임시 폴더에 돌려 손실이 유한하고 `metrics.json` · `last.pth` 가 생기는지, `last.pth` 를 다시 읽어 같은 입력에 같은 출력이 나오는지 확인한다.
- 끝에 `ALL PASS` 또는 실패한 항목을 찍는다.

## 8. 보고

만든 파일, 줄 수, `smoke_sparse_standalone.py`(데이터 없이 · `--root /mnt/SSD2/dset/MUSES`)의 출력 끝부분, `python tools/eval_harness_guard.py --check` 출력, 확신이 없는 부분을 적는다.
