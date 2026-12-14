# DRN-261214-02 · 구조 안내 어댑터(SGA) S 팔, DINOv3 ViT-L, DELIVER 3시드 — 계획

등록: 2026-12-14, analysis 세션. user 직접 지시("응 ViT-L 구조안내 어댑터 3시드 등록하고 monitoring에 보내줘").
가설·기준·기준선의 정본은 `lab-plan show DRN-261214-02`. 판정은 method 세션 또는 user 가 한다.
DRN-261210-02 계획 7절의 2단계를, 대조 팔(P · S-전용) 결과를 기다리지 않고 앞당긴 것이다.

## 무엇을 보는 실험인가
구조 안내 어댑터는 ViT-B 에서 기준보다 높았지만(val +1.74, test +0.66, 결측 15조합 test +1.10, 2시드 평균) ViT-B 모델은 CAFuser·DGFusion 을 넘지 못한다.
논문의 비교 표는 학습 파라미터가 같은 급인 ViT-L 로 서야 하므로, ViT-L 단일 패스에 같은 어댑터를 붙여 효과를 잰다.

## 설정
| 시드 | config | 같은 시드 기준(단일 패스) |
|---|---|---|
| 20260821 | `configs/levine-deliver_rgbdel_P46_c3only_seed20260821_screen40_A2L9sgaSideL_1gpu.yaml` | test 59.56 |
| 20260902 | `configs/levine-…seed20260902…A2L9sgaSideL_1gpu.yaml` | test 58.84 |
| 20260903 | `configs/levine-…seed20260903…A2L9sgaSideL_1gpu.yaml` | test 58.17 |

- 원본 = `configs/levine-deliver_rgbdel_P46_c3only_seed20260903_screen40_A2L9singlepass_1gpu.yaml`. 바뀐 변수 = `MODEL.SGA` 블록(ENABLE true · GUIDE side · PASS offsets · PLACEMENT inblock · DIM 32 · STRUCT_DIM 128). 부수 = TRAIN.SEED · SAVE_DIR.
- 같은 시드의 단일 패스 config 와 yaml 을 대조했다: 차이는 `MODEL.SGA`, 경로 키(DATASET.ROOT · TEST.FILE · SAVE_DIR), 쓰이지 않는 `TEACHER_CKPT`, 그리고 s821 은 `TRAIN.DDP`(기준은 GPU 2장, 이 항목은 1장)뿐이다.
- 실제 config 로 모델을 만들어 센 값(허브 CPU, 2026-12-14): `[SGA] params` 1,377,632 · `total_trainable` 75,352,831. 12-11 기록의 ViT-L 어댑터 파라미터 수와 일치한다.
- config 는 levine 경로 기준이다. 다른 서버에 배치하면 경로 키만 바꿔 파생한다.

## 기동 검증 (manager, DRN-261210-02 계획 5절과 같다)
- 로그 `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=1377632`, `total_trainable=75352831`.
- `backbone=vit_large_patch16_dinov3` 줄이 있고 `falling back` 이 없다. torchvision 이 CUDA 연산을 포함해야 한다(`deform_conv2d`).
- 24GB 카드에서 ViT-L + 어댑터의 메모리는 미실측이다. 단일 패스 ViT-L 은 3090 에서 돌았다. OOM 이면 알려 달라.

## 평가 (런마다)
legal v2 test · val, 결측 15조합 test(단일 센서 결측 4조합 평균 포함), 부분 결측 r=0.5, 센서 고장 5분할. `probe_sensor_reliance` 는 analysis 가 잰다(`--gpu` 로 장치 지정).

## 읽을 때 주의
- 대조 팔 결과가 나오기 전에 시작한다. 대조 팔이 실패해도 이 결과는 "어댑터를 붙인 기준 모델"의 값으로는 쓸 수 있지만, 제안 기여의 근거가 되지는 않는다.
- 채택 기준의 +0.3 은 ViT-L 3시드의 시드 간 범위(test 1.39)보다 작다.

## 정정
