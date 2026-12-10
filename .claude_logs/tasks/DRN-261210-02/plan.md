착수(running) 후 본문 수정 금지 — 바꿀 일은 맨 아래 '정정' 절에 날짜와 함께 덧붙인다.

# DRN-261210-02 · 구조 안내 어댑터(SGA) 1단계 — 계획

- id: DRN-261210-02 · kind: experiment · 문제(PRB): PRB-DRN-261020-01
- 등록: 2026-12-10, 세션 "mmsam | manuscript discussion". user 직접 지시(12-10): "효과와 근거를 알 수 있으려면 판정을 진행해야하지 않나, 코드작성 먼저하고 배치할 수 있게 계획 짜줘".
- 판정은 lab-plan `DRN-261210-02` 한 곳에만 남긴다(method 세션 또는 user). 이 문서는 계획이다.
- 제안의 근거·선행 조사·전체 단계: `.claude_logs/decisions/2026-12-10-cross-sensor-exchange-proposal.md`(개정 5)와 같은 폴더의 조사 보고 5건.

## 1. 무엇을 보는 실험인가

동결 백본을 여러 센서가 공유하는 모델에서, 모든 센서의 원본을 보는 고해상 곁가지가 "어디를 볼지"(변형 합성곱의 오프셋과 변조)를 정하고 각 센서의 백본 특징이 그 자리에서 자기 값만 모으는 어댑터가 효과가 있는지 본다. 곁가지에서 백본 쪽으로 넘어가는 것은 좌표와 변조 값뿐이다. 백본 가중치는 풀지 않는다.

## 2. 팔과 설정

기준 = DINOv3 ViT-B 단일 패스(DRN-261207-01, 시드 821 · 902). 모든 팔은 `MODEL.SGA` 블록만 다르다(부수 = SAVE_DIR). 파생 스크립트가 그 밖의 키가 기준 config 와 같음을 확인했다.

| 팔 | MODEL.SGA | 뜻 | config(시드 20260821 · 20260902) | 어댑터 파라미터 | 학습 파라미터 합 |
|---|---|---|---|---|---|
| 기준 | 없음 | DINOv3 ViT-B 단일 패스 | `configs/b200-deliver_rgbdel_P46_c3only_seed{시드}_screen40_A2L9singlepassB_1gpu.yaml` | 0 | 52,566,367 |
| S | GUIDE side · PASS offsets · PLACEMENT inblock | 제안: 곁가지가 자리를 정하고 센서는 자기 값만 모음 | `…_A2L9sgaSideB_1gpu.yaml` | 1,103,200 | 53,669,567 |
| P | GUIDE self · PASS offsets · PLACEMENT inblock | 자리를 자기 특징에서 정하는 기존 변형 합성곱 어댑터. 곁가지 안내의 몫을 가름 | `…_A2L9sgaSelfB_1gpu.yaml` | 892,912 | 53,459,279 |
| V | GUIDE side · PASS values · PLACEMENT inblock | 곁가지의 값을 주입(ViT-Adapter 식). 좌표와 값을 가름 | `…_A2L9sgaValB_1gpu.yaml` | 577,012 | 53,143,379 |

- 공통: DIM 32, STRUCT_DIM 128, 적용 지점 = 탭 블록 4개(ViT-B 는 3 · 6 · 9 · 12), 768 크롭, 배치 1(accum 으로 eff-batch 16), bf16, 40 epoch, GPU 1장.
- config 는 B200 경로 기준이다. 다른 서버에 배치하면 manager 가 경로 키만 바꿔 파생한다(`MODEL.SGA` · 시드 · 배치 · accum 은 그대로).
- 코드: `semseg/models/reliadino/sga.py`(어댑터), `encoder.py`(탭 hook 에서 적용), `hires_adapter.py`(stem 의 센서별 특징을 함께 반환), `model.py`(`MODEL.SGA` 배선). 꺼져 있으면 forward 와 state_dict 가 기존과 같다.

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

Δ = 같은 시드 짝의 차이, 학습기 val-best, legal v2 @1024, 공식 25클래스.

- 진행: `S − 기준` 의 val 평균 Δ ≥ +0.8 이고 두 시드 모두 양수, test 평균 Δ ≥ 0, 결측 15조합 test Δ ≥ −0.5, 센서 하나만 손상한 평가 Δ ≥ −0.5.
- 제안 기여로 세울 수 있는 조건(둘 다): `S − P` 가 val 또는 강건 축 하나에서 평균 +0.3 이상이고 두 시드 모두 양수 · `S − V` 가 val 또는 강건 축 하나에서 평균 +0.5 이상이고 두 시드 모두 양수이며 나머지 축에서 0.5 넘게 낮지 않음.
- 조건이 성립하지 않으면 제안 기여로 세우지 않는다(실증 연구 틀로 돌아가 비교 행으로만 싣는다).
- 기각: `S − 기준` 의 val 평균 Δ < +0.3, 또는 결측 15조합 test Δ ≤ −1.5, 또는 센서 하나만 손상한 평가 Δ ≤ −1.5.
- 감시: epoch 10 의 학습기 val 이 같은 시드 기준의 epoch 10 값(시드 821 은 59.85)보다 3 이상 낮으면 user 에게 보고한다.
- "빠진 센서를 스스로 덜 쓴다"는 서술은 0 채움에서 stem 의 센서 무게가 정상의 절반 이하인 센서가 넷 중 셋 이상, 두 시드에서 성립할 때만 쓴다.

기준값(DRN-261207-01, 시드 821 / 902): legal v2 test 54.88 / 55.68 · val 64.20 / 65.20 · 결측 15조합 test 45.19 / 45.88.

## 4. 배치 순서 (GPU 시간이 모자랄 때의 우선순위)

1. S 시드 821, S 시드 902: `S − 기준` 이 기각 기준에 걸리면 P 와 V 는 돌릴 이유가 없다.
2. P 시드 821, V 시드 821.
3. P 시드 902, V 시드 902.

자리가 있으면 여섯 런을 함께 돌린다. 순서는 자리가 모자랄 때만 적용한다.

## 5. 기동 전 확인과 기동 검증 (manager)

- 기동 전(S · P 팔만 해당): 그 서버의 torchvision 이 CUDA 연산을 포함하는지 확인한다. S 와 P 는 `torchvision.ops.deform_conv2d` 를 GPU 에서 쓴다(V 는 쓰지 않는다). `python -c "import torchvision; print(torchvision.__version__, torchvision.version.cuda)"` 의 둘째 값이 None 이면 그 환경에서는 S · P 를 돌릴 수 없다.
- 로그에 `[SGA] guide=… pass=… placement=inblock dim=32 struct_dim=128 params=…` 줄이 있고 팔과 일치한다(params 는 2절의 표).
- `backbone=vit_base_patch16_dinov3` 줄이 있고 `falling back` 이 없다.
- `total_trainable` 이 2절 표의 값과 같다.
- iteration 이 전진하고(25초 간격으로 두 번 확인), GPU 사용률이 0 이 아니고, 첫 val 을 통과한다.
- epoch 30 이전에 어댑터 토글 점검을 한 번 한다: `python tools/module_ablation.py --cfg <평가 config> --model_path <그 시점 ckpt> --conditions cloud --split test --max-imgs 40 --toggles sga_off --out <prefix>`. 어댑터를 껐을 때 예측이 전혀 달라지지 않으면(ΔmIoU 0.00, 예측 일치율 1.000) 배선 문제이므로 멈추고 알린다.

## 6. 평가 (런마다)

- 평가 config 는 학습 config 에서 파생해 `MODEL.SGA` 블록을 그대로 둔다. `val.py` 는 `strict=False` 로 읽으므로 블록이 빠지면 어댑터 없이 조용히 채점된다. 평가 로그의 `[val] ReliaDINO loaded: missing=0 unexpected=0` 을 확인한다.
- legal v2 test · val(1024, 배치 1).
- 결측 15조합 test(조합별 CSV 보존). 단일 센서 결측 4조합의 평균을 따로 낸다.
- 부분 결측 r = 0.5(조합별). 단일 센서 4조합의 평균을 따로 낸다.
- 센서 고장 5분할.
- 기준 모델(DRN-261207-01 의 두 시드)도 부분 결측과 센서 고장 5분할을 같은 도구로 잰다(값이 없다).
- 무게 측정(S · V): 센서 하나를 0 으로 채운 입력에서 어댑터의 센서 무게(`encoder.sga._last_sel`)의 그 센서 평균과 정상 입력에서의 값의 비.
- 누출 측정(전 팔): 센서 하나만 손상했을 때 다른 센서의 백본 마지막 토큰 변화(상대 L2). 기준과 P 는 구조상 0 이어야 한다.

## 7. 이후 단계 (S 가 통과했을 때만, 따로 등록한다)

- 1b: S-전용(GUIDE side_private), S-탭(PLACEMENT taps), F(FuseAdapt 식 값 교환) 각 2시드.
- 2: DINOv3 ViT-L 3시드.
- 백본: DINOv3 ViT-B 셋째 시드, DINOv2 ViT-B 기준과 S 각 3시드.
- 3: MUSES, MCubeS.

## 8. 위험과 읽을 때 주의할 점

- 값을 넘기지 않으므로 V 가 S 보다 높게 나올 수 있다. 그러면 제안 기여로 세울 수 없다.
- 팔마다 어댑터 파라미터 수가 다르다(S 1.10M · P 0.89M · V 0.58M). V 는 센서 자신의 특징을 읽지 않는 구조라 센서별 축소 투영이 없다. S 와 V 의 차이를 읽을 때 이 차이가 섞여 있음을 적는다.
- `inblock` 은 뒤 블록이 보는 특징을 바꾼다. 초기에는 되돌리는 투영이 0 이라 기준과 같은 출력에서 시작한다(학습 모드 · 평가 모드 모두 확인).
- 같은 시드라도 첫 step 의 loss 가 팔마다 다르다(CPU 확인: 기준 13.91 · S 14.34 · P 13.91 · V 15.11). 초기 가중치와 초기 출력은 기준과 같으므로 데이터 순서나 증강 난수의 차이로 추정한다(새 모듈의 초기화가 난수를 소비한다. 원인은 분리해 확인하지 않았다). 같은 시드 짝이라도 데이터 순서까지 같은 짝은 아니다.
- B200 은 GPU 0 · 1 만 쓰고 2026-12-14 까지다. 런당 40 ~ 48시간이라 여섯 런을 B200 에서 끝내기 어렵다.
- GPU · bf16 에서의 실행은 이 세션에서 확인하지 못했다(CPU 와 CPU autocast 만 확인).

## 정정
