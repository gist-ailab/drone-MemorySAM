# DRN-261210-01 · 고해상 경로의 센서 선택 — 제안과 사전 기준

- 등록: 2026-12-10, 세션 "mmsam | manuscript discussion". user 직접 지시(12-10): "가 등록하고 b200에 대기걸어줘", "내말은 부품에서 개선 여지가 있냐는거였어".
- 판정은 lab-plan `DRN-261210-01` 한 곳에만 남긴다. 이 문서는 근거와 계획이다.

## 1. 왜 이 부품인가 (진단)

| 실측 | 출처 | 함의 |
|---|---|---|
| 고해상 경로에서 우리가 만든 부분은 "센서별 1×1 투영을 거쳐 더함" 하나다. stem·extractor·주입 없는 형태는 ViT-Adapter 와 DINOv3 어댑터에서 가져왔다 | `semseg/models/reliadino/hires_adapter.py` `SpatialPrior.forward`, `model._encode_all` | 부품 수준에서 바꿀 수 있는 고유 지점은 센서를 합치는 방식이다 |
| 고해상 경로 입력을 RGB 만으로 바꿔도 test Δ 가 −2.13 / +0.29 로 시드마다 갈렸다 | DRN-261113-01 (method inbox 2026-11-23 기록) | 센서 합의 기여가 측정되지 않았다 |
| stem 을 센서별로 따로 둬도 test +0.36 / 0.00 | DRN-261113-02 | stem 을 센서별로 나누는 것은 효과가 없다 |
| 단일 패스 4센서 모델에 RGB 만 남기면 전체는 RGB 전용 모델과 같다(test −0.04 · val +0.20). 얇은 4클래스(Pole·TrafficSign·Pedestrian·Static)는 test 에서 0.57 / 2.24 낮다 | DRN-261208-01 | 센서가 빠졌을 때 세부 쪽에 작은 격차가 있다(2시드, 약한 근거) |
| 고해상 특징 통계로 실제 열화를 가려내기는 어렵다(AUROC MB 0.66 · LJ 0.62 · EL 0.61, UE 0.94) | DRN-261028-01 | 미세한 열화의 감지는 기대하지 않는다. 대상은 통째 결측과 강한 손상이다 |
| 추론 때의 신뢰도 재가중, 무감독 게이트, zero-init 잔차 결선은 여러 세대에서 효과가 없었다 | 실패-키 문서(experiments/analysis/2026-07-20-failure-keys-…) | 덧붙이는 게이트가 아니라 기존의 합을 대체하고 주 손실을 직접 받는 형태여야 한다 |

## 2. 무엇을 바꾸는가

새 옵션 `MODEL.HIRES_ADAPTER.SENSOR_SELECT`: `none`(기본) · `tap` · `stem` · `both`. 이 항목은 `both` 를 쓴다.

- `stem`: 센서별 투영 특징 `pj_m` 에 센서 공유 1×1 conv(레벨별, 0 초기화)로 점수를 매기고 센서 축 softmax 가중치 `w_m` 로 `n·Σ_m w_m·pj_m` 을 만든다. 초기에는 `w_m = 1/n` 이라 지금의 합과 같다.
- `tap`: extractor 의 MSDeformAttn 이 센서별 투영 탭을 레벨로 읽는다(`n_levels` 1 → 센서 수). attention weight 는 쿼리에서 예측하고 (센서 × 샘플 점) 전체에 softmax 한다.
- `none`: 기존 코드와 forward·`state_dict` 가 같다.
- 추론 때 어느 센서가 빠졌는지 알려 주는 입력은 없다.
- 분석용 stash(평가 모드에서만): `hires._last_stem_sel`(레벨별 센서 가중치), `hires._last_tap_attn`(extractor 별 센서 attention 질량).

학습 방식은 단일 패스 그대로다(센서별 독립 손상 확률 0.5, 그중 통째 결측 0.2, 강도 상한 0.3 / 0.6 / 1.0).

## 3. 사전 기준 (lab-plan 등록 내용과 같다)

Δ = 센서 선택 − 단일 패스, 같은 시드(821 · 902 · 903), 학습기 val-best, legal v2 @1024, 공식 25클래스.

- 채택: 정상 입력 test 3시드 평균 Δ ≥ −0.3 이면서 다음 중 하나
  - 결측 15조합 test 평균 Δ ≥ +0.5, 세 시드 모두 양수
  - 센서 고장 5분할 평균 Δ ≥ +0.5, 세 시드 모두 양수
  - RGB 만 남긴 조합의 얇은 4클래스 평균 Δ ≥ +1.0, 세 시드 모두 양수
- 기각: 세 강건성 축 모두 |평균 Δ| < 0.3, 또는 정상 입력 test 평균 Δ ≤ −0.5
- "센서를 고른다"는 서술은 기제 확인이 될 때만 쓴다: 센서 하나를 0 으로 채웠을 때 그 센서의 stem 가중치 평균과 tap attention 질량이 0.8/n 미만(네 센서 중 셋 이상).
- 감시: epoch 10 의 학습기 val 이 같은 시드 단일 패스의 epoch 10 값보다 3 이상 낮으면 user 에게 보고한다.

비교 기준값(단일 패스, 시드 821 / 902 / 903): test 59.56 / 58.84 / 58.17 · 결측 15조합 50.68 / 50.21 / 48.35 · 센서 고장 5분할 56.17 / 55.61 / 55.14 · RGB 만 남긴 조합 55.98 / 56.43 / 56.17.

## 4. 선행 연구에서의 위치

조사 결과(2026-12-10, 문헌 조사 에이전트. 논문 페이지를 열어 확인했다고 보고했으나 이 세션이 원문과 대조하지는 않았다. 수식·수치를 인용하기 전에 PDF 원문으로 대조할 것).

- **tap(센서를 레벨로 읽는 deformable attention)은 이미 있는 연산이다.** 새 기법이라고 쓸 수 없다.
  - CRN(Kim 외, ICCV 2023, arXiv 2304.00670): 밀집 BEV 쿼리가 카메라·레이더 BEV 맵 각각에서 샘플링하고 가중치를 (modality × 샘플 점)으로 정규화한다. 연산이 사실상 같다. BEV 평면, 센서 2개.
  - DAMSDet(Guo 외, ECCV 2024, arXiv 2403.00326): 가시광·적외선 맵에서 modality 별 오프셋으로 샘플링하고 (modality × level × 점)으로 정규화한다. 검출의 객체 쿼리.
  - MetaBEV(Ge 외, ICCV 2023, arXiv 2304.09801), MS-DETR(arXiv 2302.00290)도 같은 계열이다. FUTR3D(arXiv 2203.10642)는 센서별 샘플링 뒤 연결과 MLP 로 합치고 센서 축 정규화가 없어 구분된다.
- **stem(위치별 센서 축 softmax 가중 합)도 이미 있는 연산이다.** SA-Gate(Chen 외, ECCV 2020, arXiv 2007.09183)의 aggregation 과 ASFF(arXiv 1911.09516)가 같은 형태다. CMNeXt 의 Self-Query Hub 는 위치별 hard 선택이다.
- **ViT-Adapter 를 여러 센서로 확장한 연구**(Multimodal SAM-adapter arXiv 2509.10408, HAPNet arXiv 2404.03527, HFIT arXiv 2502.06219, UniRGB-IR arXiv 2404.17360)는 모두 ViT 에 한 입력(주로 RGB)만 넣고 다른 센서는 conv prior 쪽에서 미리 합친다. 센서마다 동결 백본을 통과시키고 extractor 가 센서별 특징을 따로 읽는 구성은 찾지 못했다(검색이 망라적이지는 않다).
- **결측 표시 없이 학습했을 때 가중치가 고장난 센서에서 실제로 빠지는지**를 밀집 분할에서 정량으로 보인 선행은 찾지 못했다. 가까운 것은 GIF(Kim 외, ACCV 2018, arXiv 1807.06233: 무작위 손상으로 학습하면 빈 RGB 의 게이트가 0 근처로 감), MoME(CVPR 2025, 배정기를 고장 레이블로 지도 학습), DAMSDet(정성 그림)이다.

쓸 수 있는 표현의 수위:
- "CRN·DAMSDet 식의 multi-modal deformable cross-attention 을 ViT-Adapter 식 extractor 에 가져와, 동결 백본의 센서별 특징을 레벨로 읽는다." "SA-Gate·ASFF 식의 위치별 softmax 선택을 센서 축에 적용한다."
- 조합(동결 백본을 센서마다 통과 + 주입 없는 고해상 경로 + 센서를 레벨로)은 "to our knowledge"를 붙여 쓸 수 있어 보이나 확신은 중간이다.
- 논문의 틀(새 기법 주장 없음, user 12-10)과 맞는다. 이 항목이 채택돼도 "채택한 부품"으로 적는다. 고유하게 보일 수 있는 것은 기제 측정(3절의 기제 확인)이다.

## 5. 실행

- 코드: labcode 워커가 작성(llm-route 작업 20261210-135624), discussion 세션이 검수했다.
  - diff 정독(hires_adapter.py · model.py), 스모크 3종 통과(`tools/smoke_hires_sensor_select.py` 6항목, `tools/smoke_hires_modals.py`, `tools/smoke_hires_adapter.py`).
  - 실제 설정(시드 821)의 CPU 학습 루프 20 step: backbone=vit_large_patch16_dinov3, `sensor_select=both`, 학습 파라미터 74,863,715(none 은 73,975,199), 오류 없음.
  - 확인하지 못한 것: GPU·bf16 에서의 속도와 메모리(tap 모드는 샘플 점이 센서 수만큼 늘어난다).
- 설정: `configs/b200-deliver_rgbdel_P46_c3only_seed{20260821,20260902,20260903}_screen40_A2L9hsel_1gpu.yaml`.
- 학습: elice-b200 의 GPU 0·1 안에서만(user 12-10), 세 런 동시, 배치 1. B200 은 12-15 부터 쓸 수 없으므로 12-14 까지 평가를 끝낸다.
- 평가: legal v2 test · val, 결측 15조합 test(조합별 · 클래스별), 센서 고장 5분할, 기제 probe(센서 하나씩 0 으로 채운 입력에서 stash 를 읽는다).

## 6. 위험

- 효과가 없을 수 있다. 같은 계열의 선택 모듈이 과거에 여러 번 무효였다.
- stem 만 · tap 만의 분해는 GPU 와 기한 때문에 하지 않는다. 채택되면 분해를 뒤에 채운다.
- 채택하면 MUSES · MCubeS 도 다시 학습해야 한다. B200 종료 뒤라 다른 서버가 필요하다.
