## 한 일
- FuseAdapt 를 로컬 v1 변환본과 arXiv v2(NeurIPS 판)로 식·부록까지 대조했다.
- 선행 PDF 24편을 새로 받아 변환본을 grep 으로 확인했고, 웹 검색은 9회 했다.
- 기록의 arXiv 번호 12개는 원문 제목과 모두 일치한다.

## 결과

표 가. 같은 뼈대(동결 백본 안 저랭크·병목 잔차 교환)

| 선행 | arXiv·학회 | 후보와 같은 점 | 다른 점 | 확인 |
|---|---|---|---|---|
| FuseAdapt | 2610.21779 · NeurIPS 2026 Poster | 동결 VFM(DINOv2) 공유, 센서별 Q/V LoRA, FFN 저랭크 잔차를 토큰별 softmax 무게로 센서 사이에 교환, 끝에서 평균 | 무게는 받는 토큰의 선형 router 출력(noisy gating)뿐, 빠진 센서는 α=0 마스크, 학습 섭동은 센서 통째 결측(Bernoulli 0.5)뿐, 무게 분석 없음 | 원문 v2 §3.1 식 5–8, 부록 A 표 11, D 표 14, F.2·F.3, H 표 19(v1 은 부록 C·E.2·E.3·G, 표 13·18) |
| StitchFusion | 2408.01343 · ACM MM 2025 | 공유 백본의 블록 안(MHSA 뒤, FFN 뒤)에서 센서 쌍끼리 병목 adapter 잔차를 교환 | 무게 없음(상대 센서의 MLP 출력을 그대로 더함), 결측·손상 실험 없음. 그림 3 은 "Shared&Frozen"이나 FuseAdapt 표 1 은 학습 파라미터 68.02M 로 적어 동결 여부 불확실 | 원문 §3.2.2–3.2.7 식 3–10, 그림 3 |
| BAT | 2312.10611 · AAAI 2024 | 동결 ViT 를 두 센서가 공유, 매 층 MHSA·MLP 단계에서 병목 adapter 로 양방향 교환 | 무게 없음(덧셈), 추적 과제, 2센서 | 원문 Bi-directional Adapter 절 식 6–7, 그림 3 |
| CPAL | arXiv 없음 · IEEE TCSVT 35(6), 2025 | 동결 backbone(InternImage) 공유, 센서별 LoRA, 층마다 양방향 병목 prompt 를 상대 흐름에 잔차로 더함(RGB+X 의미 분할) | 무게 없음, 2센서, 결측 실험 없음 | 저자 수락본 PDF §III-B 식 3–4·7–12, 서지는 Crossref |
| MFNet(MMAdapter·MMLoRA) | 2410.11160 · IEEE TGRS 2025 | 동결 SAM 인코더를 두 센서가 공유, 블록 안에서 상대 센서의 저랭크 출력을 섞음 | 무게가 입력과 무관한 계수 λ(학습 여부 미확인), 2센서(광학+DSM) | 원문 §III-A·B, 식 9 |
| CoLA | 2604.03314 · ICML 2026 | 동결 이중 인코더, 모달 내 LoRA 와 별도의 모달 간 저랭크 경로(주는 쪽 내용으로 생성) | 주는 쪽을 전역 pooling 한 벡터로 r×r 행렬을 만듦(위치별 무게 아님), 시각-언어·음향-시각 과제 | 원문 §3.2 식 4–6 |

표 나. 주는 쪽 내용이 무게에 들어가는 교환과 지정 후보

| 선행 | arXiv·학회 | 후보와 같은 점 | 다른 점 | 확인 |
|---|---|---|---|---|
| SA-Gate | 2007.09183 · ECCV 2020 | 인코더 각 단에서 같은 위치의 두 센서 특징을 이어 붙여 센서 축 softmax 무게를 만들고 양쪽 흐름에 되돌림 | 백본 전체 학습, 2센서(RGB-D), 저랭크 아님, 결측·손상 없음 | 원문 §3.1 식 1–8, BMP 문단 |
| CMX(CM-FRM) | 2203.04838 · IEEE T-ITS | 단마다 두 센서 내용을 이어 붙여 만든 채널·공간 무게로 상대 특징을 보정해 다음 단으로 넘김(양방향) | 전체 학습, 2센서, sigmoid 무게 | 원문 §III-B, 식 3 |
| GeminiFusion | 2406.01210 · ICML 2024 | 매 층 같은 위치 화소끼리 cross-attention, key 가 주는 쪽 토큰과 관계 판별기 φ(X1,X2)로 정해짐, 파라미터 공유(LN 제외) | 전체 학습(MiT·Swin), 저랭크 아님, 결측·손상 언급 없음 | 원문 §3.3 식 3–6, §3.4, 표 8·9 |
| CrossWeaver | 2604.02948 · arXiv | N 센서, 인코더 단마다 받는 쪽 query 와 주는 쪽 key 의 교차 attention 뒤 토큰별 센서 축 softmax(식 12)로 섞어 잔차로 더함, 결측은 0 채움(마스크 없음) | MiT-B0 전체 학습, 손상 학습 없음, 무게 분석 없음(특징 그림만) | 원문 §3.3 식 5–15, §4.2 |
| SDSTrack | 2403.16002 · CVPR 2024 | 동결 ViT 를 두 센서가 대칭으로 통과, 융합 단에서 동결 MSA 를 교차 attention 으로 쓰고 adapter 만 학습, 패치를 0 으로 가리는 학습과 센서 누락 평가 | 추적, 2센서, 전 토큰 attention(같은 위치 한정 아님), 무게 분석 없음 | 원문 §3.1.2 식 5–8, §3.2.1, §4.3 표 4 |
| MoBaNet | 2603.17705 · arXiv | 공유 동결 ViT(DINOv2·SAM)를 두 센서가 통과, 단마다 두 흐름 토큰으로 만든 prompt 를 양쪽 adapter 에 주입, 한 센서만 국소 0 마스킹하는 학습, DSM 0 채움 평가 | 이어 붙임 기반(센서 축 정규화 없음), 병목 adapter, 2센서, 무게 분석 없음 | 원문 §III-A·B·D, §IV-E 표 V |
| RegisterBridgeMM | 2608.04833 · arXiv | 동결 DINOv3 두 흐름, 층 2·5·8 에서 한쪽 register 가 상대 patch 를 cross-attention 으로 읽음(양방향) | LoRA 없음, patch 토큰은 직접 갱신되지 않음, 검출, 결측·손상 없음 | 원문 §III-A·C |
| TokenFusion | 2204.08721 · CVPR 2022 | 층 안에서 같은 위치 토큰을 교환 | 받는 토큰 자기 점수만으로 hard 치환(주는 쪽 내용 무관) | 원문 §3.2 |
| CMNeXt(Self-Query Hub) | 2303.01480 · CVPR 2023 | 단마다 보조 센서 가운데 위치별로 선택 | 주는 쪽 자기 점수와 hard max(받는 쪽 무관), RGB 중심 비대칭, 선택 통계 없음 | 원문 §3.2 식 1–3 |
| MoME | 2503.19776 · CVPR 2025 | 고장별 배정 비율을 표로 보고 | 백본 밖(쿼리 디코더 배정), 고장 레이블로 지도한 hard router | 원문 §3.3–3.4 식 3, 표 5 |
| DAMSDet | 2403.00326 · ECCV 2024(학회 미확인) | (센서×레벨×점)으로 정규화하는 deformable attention | 디코더의 객체 쿼리, 무게와 오프셋은 query 의 선형 사상, 무게는 정성 그림만 | 원문 §3.3, Fig. 5 |
| CRN | 2304.00670 · ICCV 2023 | (센서×점)으로 정규화하는 deformable attention, 통지 없는 센서 누락 평가 | BEV 융합 단, query 는 두 센서 특징의 연결, mAP 만 보고 | 원문 §3.3 식 7, 부록 B, 표 8 |
| MM-SAM · MLE-SAM | 2408.09085 · 2412.04220(학회 미확인) | 동결 SAM 계열과 센서별 LoRA, 내용 기반 센서 무게 | 백본 뒤 융합(백본 안 교환 없음), 무게는 정성 그림 한 장 또는 분석 없음 | 원문 MM-SAM §3(SFG), MLE-SAM §III |
| MoT | 2411.04996 · TMLR 2025 | 모달별 파라미터와 전 토큰 self-attention | 처음부터 학습하는 생성 모델, 화소 정렬 센서 아님 | 초록 |

표 다. 고장 센서에서 무게가 빠지는지의 측정

| 선행 | arXiv·학회 | 후보와 같은 점 | 다른 점 | 확인 |
|---|---|---|---|---|
| GIF | 1807.06233 · ACCV 2018 | 통지 없이 센서별 무작위 손상(비움·가림·조명·노이즈)으로 학습. RGB 를 비우면 RGB 게이트 평균이 0 근처, LiDAR 는 1 근처임을 히스토그램으로 보고. 부분 가림은 그 영역만 감소 | 검출(SSD), 2센서, 백본 뒤 다중 스케일 게이트 | 원문 §3.1 식 1–5, §3.2, §4.2 Fig. 4·5 |
| Selective Sensor Fusion | 1903.01534 · CVPR 2019 | 통지 없는 손상 학습, 손상 7종별 센서 선택 비율을 수치로 보고(영상 결측 시 관성 특징 90% 초과) | 시각-관성 주행 거리 추정, 2센서 | 원문 §3.2–3.3, §4.7 Fig. 5 |
| ARGate | 1901.10610 · arXiv(학술지 투고본) | 손상 채널과 정상 채널의 융합 무게 분포를 비교 | 보조 손실 없는 게이트(NetGated)는 손상 채널에도 0.4 부근 봉우리가 남음, 행동 인식 데이터 | 원문 §6.1, Fig. 6 |
| 강건성 벤치 | 2503.18445 · CVPR 2025 워크숍 | 0 채움, 부분 0, 노이즈를 통지 없이 넣는 평가 규약 | mIoU 만 보고, 무게 분석 없음 | 원문 §3.2.1–3.2.3 |

표 라. ViT-Adapter 계열(질문 5)

| 선행 | arXiv·학회 | 후보 변형과 같은 점 | 다른 점 | 확인 |
|---|---|---|---|---|
| ViT-Adapter | 2205.08534 · ICLR 2023 | conv 곁가지(spatial prior)와 injector·extractor | 단일 영상, 백본 미세조정 | 원문 §1 |
| MM SAM-adapter | 2509.10408 · arXiv | 곁가지가 두 센서를 받고 injector·extractor 로 ViT 와 교환 | ViT 입력은 RGB 하나, 주입은 RGB 흐름 한 곳, SAM 미세조정(layer-wise lr decay 0.9) | 원문 §3.1.1–3.1.3 식 1–3, 표 9·10 |
| HAPNet | 2404.03527 · Biomimetic Intelligence and Robotics 게재 승인 | 곁가지(RGB+T)의 주입과 되읽기 | ViT 입력은 RGB 하나(표 5: RGB+T 를 넣으면 58.9, RGB 만 60.9), VFM 미세조정 | 원문 §3.1, 식 1, 표 5 |
| UniRGB-IR | 2404.17360 · ACM MM 2025 | 동결 ViT 와 곁가지(RGB+IR) 주입 | ViT 입력은 RGB 하나, 주입만 있음(되읽기 없음) | 원문 §3.1, §3.3 식 2–3 |
| HFIT | 2502.06219 · arXiv | 동결 ViT 와 곁가지(RGB+상대 깊이)의 주입과 되읽기 | ViT 입력은 RGB 하나 | 원문 §I, §III-A |

1. FuseAdapt 와의 차이는 실재하지만 좁다. router 입력은 받는 흐름의 토큰뿐이고(식 5, 부록 H), 빠진 센서는 α=0 으로 통지되며(식 5, 부록 F.3), 합성 노이즈나 부분 손상 평가는 없다(부록 D 표 14 는 DELIVER 에 원래 있는 날씨·센서 열화 분할의 mIoU 뿐이다). 교환 무게 분석도 없다. 후보는 같은 기제 계열의 변형이고, 차이는 무게의 조건, 통지 없음, 손상 학습, 무게 측정이다. FuseAdapt 표 11 이 위치별 센서 축 attention 융합을 52.79(자기 방법 57.62)로 보고한 점은 반박 근거가 될 수 있다.
2. 있다. SA-Gate, CMX, GeminiFusion, CrossWeaver 가 백본 안에서 받는 쪽과 주는 쪽 내용으로 무게를 정한다. 동결 백본으로 좁혀도 SDSTrack, RegisterBridgeMM, MoBaNet 이 있다. 후보에 남는 것은 동결 VFM, 센서별 LoRA, 같은 위치 저랭크 잔차, 센서 3개 이상, 센서별 독립 손상의 결합뿐이고, 이 결합을 한 편에서 찾지는 못했다.
3. 멀티센서 의미 분할에서는 찾지 못했고, 다른 과제에는 있다. GIF(검출)와 Selective Sensor Fusion(주행 거리 추정)은 통지 없이 학습한 무게가 고장 센서에서 빠짐을 수치로 보였고, ARGate 는 보조 손실 없는 게이트가 빠지지 않는 경우를 보였다. MoME 는 고장 레이블로 지도한 라우터다. 측정 자체는 새롭지 않다.
4. (a) 새 기법이라고 쓸 수 없다. 부품이 모두 선행에 있다.
(b) 안전한 문장:
"We adopt the adaptation-space exchange of FuseAdapt (modality-private LoRA in a frozen backbone, token-wise routing of low-rank residuals across sensor streams) with two changes: routing weights are computed by attention over the sensor axis from both the receiving and the sending tokens, and no availability mask is provided."
"We train with independent per-sensor corruption and measure the exchange weight given to a corrupted or zero-filled sensor; such analyses exist for detection and odometry (GIF; Selective Sensor Fusion), and we are not aware of one for multi-sensor semantic segmentation."
(c) 피할 주장: "first"·"novel" 교환 구조, "first content-aware routing", 측정 전의 "reliability-aware"·"learns to ignore failed sensors", "FuseAdapt 는 통지 없는 고장을 다루지 못한다"(시험된 적이 없다), 백본이 다른 수치로 주장하는 우위.
5. (a) 네 편 모두 ViT 를 통과하는 입력은 RGB 하나다. 다른 센서는 conv 곁가지에서 RGB 와 먼저 합쳐지고, 주입은 곁가지에서 RGB 흐름 한 곳으로만 간다.
(b) 같은 구성은 찾지 못했다. 가장 가까운 것은 MoBaNet(공유 동결 ViT 를 두 센서가 통과, 두 흐름으로 만든 prompt 를 양쪽에 주입, 고해상 곁가지와 deformable attention 은 없음)과 RegisterBridgeMM 이다. DINOv3 자체 분할 헤드는 injector 를 뺀다(2508.10104 §6.3.2, arXiv HTML 조회).
(c) FuseAdapt 와의 구별 축은 경로(센서 쌍 직접 교환 대 공용 곁가지 중계), 해상도, 마스크 유무다. deformable attention 의 무게는 query 의 선형 사상이므로(CRN 부록 B) "주는 쪽 내용을 본다"고 쓸 수 없다.
"Unlike multi-sensor ViT-Adapter variants (MM SAM-adapter, HAPNet, UniRGB-IR, HFIT), where only RGB passes through the ViT, every sensor passes through the same frozen backbone with its own LoRA, and one shared side branch reads each sensor's intermediate features with multi-modal deformable attention (sensors as levels, as in CRN and DAMSDet) and injects the result back into every sensor stream."
피할 주장: "first multi-sensor ViT-Adapter", "novel symmetric injection", "content-aware sensor selection", 기제 측정 전의 "센서를 고른다".

확실: 표에서 확인 열이 "원문"인 항목(식·표를 변환본이나 PDF 텍스트에서 직접 읽음), 번호와 학회 표기(arXiv 메타데이터, FuseAdapt 는 neurips.cc 포스터 페이지).
불확실:
- 검색이 망라적이지 않다(3D 검출·BEV, 의료, 원격탐사, 2026-11 이후 arXiv 미확인).
- DAMSDet 의 ECCV 2024 표기는 arXiv 메타데이터에 없다. CPAL 은 저자 수락본으로만 확인했다.
- FuseAdapt 의 센서 축 attention 대조군이 LoRA 를 쓰는지와 놓인 위치는 본문에 없다.
- CVPR 2026 "Decoupled and Reusable Adaptation"(Liu 외)은 지정 블록의 전문가 혼합 융합까지만 확인했다.

## 막힘 / 판단 필요
- 로컬 FuseAdapt 변환본은 v1 이다. arXiv v2(2026-11-03)는 방법 절이 같고 부록 글자가 하나씩 밀리며 결측 이득 수치가 +12.56 에서 +11.25 로 바뀌었다. v2 번호를 썼다.
- 차이가 효과를 낸다고 쓰려면 같은 백본의 대조군(받는 토큰만 보는 router, 마스크 있는 판)이 필요하다.
- 질문 5 변형은 HAPNet 표 5(ViT 에 RGB+T 를 넣으면 58.9, RGB 만 넣으면 60.9)와 방향이 반대라 "RGB 만 ViT 통과" 대조군을 요구받을 수 있다.
- PDF: /home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/ · 변환본: /home/jemo/.cache/paper2md/
