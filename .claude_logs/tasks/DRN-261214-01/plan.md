# DRN-261214-01 · 구조 안내 어댑터(SGA) 대조 팔 S-전용 — 계획

등록: 2026-12-14, analysis 세션. user 직접 지시("응 그 두 팔 먼저 등록하고 monitoring에 보내줘").
가설·기준·기준선의 정본은 `lab-plan show DRN-261214-01`. 판정은 method 세션 또는 user 가 한다.

## 무엇을 보는 실험인가
S 팔(DRN-261210-02)은 모든 센서를 섞은 곁가지 구조 특징에서 오프셋 하나를 예측해 네 센서가 공유한다.
이 팔은 센서마다 자기 stem 특징만으로 자기 오프셋을 예측한다(섞지도 공유하지도 않음).
S 와의 차이가 "볼 자리를 센서들이 공유·혼합하는 것"의 몫이다.
노벨티 점검(`tasks/DRN-261210-02/analysis_novelty_signal.md` 3절 위험 2: "공유 오프셋은 FUTR3D 식 샘플러나 일반 변형 합성곱과 같다")에 답하는 팔이다.

## 함께 배치할 팔 (새 등록 아님)
P 팔(GUIDE self: 자리를 자기 특징에서 정함, 곁가지 미사용)은 DRN-261210-02 에 이미 등록돼 있고 config 도 있다.
user 지시의 "두 팔" = P 팔 + 이 S-전용 팔.

| 팔 | 항목 | MODEL.SGA.GUIDE | config (시드 20260821 · 20260902) | 어댑터 파라미터 | 학습 파라미터 합 |
|---|---|---|---|---|---|
| P | DRN-261210-02 | self | `configs/b200-…_A2L9sgaSelfB_1gpu.yaml` | 892,912 | 53,459,279 |
| S-전용 | DRN-261214-01 | side_private | `configs/b200-…_A2L9sgaPrivB_1gpu.yaml` | 1,101,664 | 53,668,031 |
| (참고) S | DRN-261210-02 | side | `configs/b200-…_A2L9sgaSideB_1gpu.yaml` | 1,103,200 | 53,669,567 |

- 파라미터 수는 2026-12-14 에 실제 config 로 모델을 만들어 센 값이다(허브 CPU). S·P 는 DRN-261210-02 계획 2절의 표와 일치한다.
- S-전용 config 는 S config 와 yaml 차이가 `MODEL.SGA.GUIDE`, `SAVE_DIR` 두 키뿐이다(스크립트로 대조).
- `tools/smoke_sga.py` ALL PASS(side_private · offsets 조합 포함).

## 기동 검증 (manager, DRN-261210-02 계획 5절과 같다)
- 로그 `[SGA] guide=side_private pass=offsets placement=inblock dim=32 struct_dim=128 params=1101664`(P 는 guide=self, params=892912).
- `backbone=vit_base_patch16_dinov3` 줄이 있고 `falling back` 이 없다. `total_trainable` 이 위 표와 같다.
- torchvision 이 CUDA 연산을 포함하는 환경이어야 한다(두 팔 모두 `deform_conv2d` 사용).
- config 는 B200 경로 기준이다. B200 은 12-15 부터 쓸 수 없으므로 다른 서버에 배치할 때 경로 키만 바꿔 파생한다.

## 평가 (런마다, DRN-261210-02 계획 6절과 같다)
legal v2 test · val, 결측 15조합 test, 부분 결측 r=0.5, 센서 고장 5분할, `tools/probe_sensor_reliance.py`(P 는 누출이 구조상 0 이어야 한다. S-전용도 센서끼리 섞지 않으므로 0 이어야 한다. 0 이 아니면 배선 문제).

## 읽을 때 주의
- S-전용은 "공유"와 "다른 센서를 봄"을 함께 뺀다. 둘을 따로 가르지는 못한다.
- 2시드, ViT-B. 시드 간 차이(val 1.0 · test 0.8)보다 작은 차이는 구분되지 않는다.
- 같은 시드라도 데이터 순서가 같은 짝은 아니다(DRN-261210-02 계획 8절).

## 정정
