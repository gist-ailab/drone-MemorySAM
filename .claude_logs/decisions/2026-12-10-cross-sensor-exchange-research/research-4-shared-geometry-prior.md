## 한 일
- 지정 문서 2건과 제안서 4절을 읽고, PDF 16편을 새 폴더에 받아 변환본을 grep 으로 읽었다.
- arXiv 번호 26개(지시문의 5개 포함)의 제목을 메타데이터와 대조했고 모두 일치했다.
- 웹 검색 19회를 논문명과 기술 용어만으로 했다. 저장소 수정, 학습·평가 실행, 하위 에이전트 생성은 하지 않았다.

## 결과
원리는 기존에 있고, 구성은 조합으로만 새롭다고 쓸 수 있다.

### 표 1-A. 다른 모달리티가 샘플링 위치나 필터를 정하는 선행

| 선행 | arXiv 번호와 학회 | 오프셋(구조)을 무엇에서 정하는가 | 어디에 적용하는가 | 값 교환 여부 | 백본 동결 여부 | 후보와 다른 점 | 확인 방법 |
|---|---|---|---|---|---|---|---|
| S-Conv(SGNet) | 2004.04534, IEEE TIP 2021 | 깊이·HHA·3D 좌표를 투영한 특징에서 오프셋과 위치별 무게 | RGB 특징의 합성곱(단일 흐름), 한 방향 | 없음(깊이 흐름이 없다) | 학습(백본 합성곱을 교체) | 출처가 한 모달, 한 방향 | 원문 초록, 식 6, 표 IV·V |
| Z-ACN | 2009.09976, ACCV 2020 | 깊이에서 기하로 계산한 2D 오프셋(학습 없음) | RGB 합성곱의 샘플링 위치, 한 방향 | 없음 | 미확인 | 학습하지 않는 오프셋 | 초록, MGSnet 3.3절의 서술 |
| Depth-aware CNN | 1803.06791, ECCV 2018 | 화소 간 깊이 유사도로 무게 조정(오프셋 없음) | 합성곱과 평균 풀링 | 미확인 | 미확인 | 무게만 조정 | 초록 |
| ShapeConv | 2108.10528, ICCV 2021 | 오프셋 없음(깊이 패치를 shape 과 base 로 분해) | 깊이 특징 | 해당 없음 | 미확인 | 모달 간 구조 전달이 아님 | 초록 |
| MGSnet | 2110.04904, 3DV 2021 | 상대 모달 특징에서 3×3 합성곱으로 오프셋. RGB-D 판은 깊이→RGB, RGB→깊이 양방향 | 자기 흐름의 병목 잔차 가지(1×1, 변형 3×3, 1×1) | 가지 안에서는 없음(바탕 HDFNet 은 융합) | 동결 서술 없음 | 오프셋이 방향별로 상대 모달에서 나옴(전 센서 혼합의 공유 오프셋이 아님), 2모달, CNN 한 단계 | 원문 3.1~3.3절 식 4~6, 표 3 |
| VCD | arXiv 없음, CVPR 2020 | F_rgb + F_d 에서 가우시안 커널의 분산(수용 영역 모양) | 합성곱 커널 마스크(적용 흐름은 미확인) | 미확인 | 동결 서술 없음 | 좌표가 아니라 커널 모양 | 원문 3.3절 식 9 |
| DKN | 1910.08373, IJCV 2020 | 가이드와 타깃 두 영상의 특징에서 무게와 오프셋 | 타깃 영상 값의 가중 평균, 한 방향 | 없음 | 학습 | 타깃만 필터링, 영상 복원 과제 | 원문 1절, 그림 2, 표 8 |
| NLSPN | 2007.10042, ECCV 2020 | RGB 와 희소 깊이를 넣은 encoder-decoder 가 비국소 이웃(좌표)과 affinity 를 예측 | 초기 깊이의 반복 전파, 한 방향 | 전파에는 없음(초기 깊이는 융합망의 출력) | 동결 서술 없음 | 깊이만 전파 | 원문 초록, 그림 2, 식 5 |
| CSPN, GuideNet, PAC, HDFNet | 1808.00150(ECCV 2018), 1908.01238(TIP 2021), 1904.05373(CVPR 2019), 2007.06227(ECCV 2020) | 가이드 또는 혼합 특징에서 affinity 나 커널 무게(오프셋 없음) | 깊이 전파, 깊이 특징 등 | 커널만 전달 | 미확인 | 무게만, 한 방향 | 초록 |
| SACNet(AFSM) | 2406.00917, IEEE TMM 2024 | RGB 와 열화상 두 특징에서 오프셋 | 열화상 특징, 한 방향 | 정렬 뒤 융합 | 미확인 | 목적이 비정렬 쌍의 정합 | 원문 III-C 식 7~8 |
| GSCNet(IAA) | 2604.26893, arXiv | 두 모달의 공유 부분공간 특징을 연결해 방향별 오프셋(예측기 2개) | 공유 가지 특징. 같은 보정을 전용 가지에 재사용, 양방향 | 정렬 뒤 디코더에서 융합 | 미확인 | 목적이 정합, 방향별 오프셋, 2모달 | 원문 III-B 식 3~5 |
| LPANet, CoDAF, TDAN | 2503.06948, 2506.16737(arXiv), 1812.02898(CVPR 2020) | 두 입력의 특징에서 오프셋 | 한쪽 특징의 정렬 | 정렬 뒤 융합 | 미확인 | 목적이 정합 | 초록 |
| CRN(MDCA) | 2304.00670, ICCV 2023 | 카메라와 레이더 BEV 특징을 연결한 query 의 선형 사상(모달별 오프셋과 무게) | 각 모달의 BEV 특징 | 있음(모달×점 가중 합) | 동결 서술 없음 | 값 융합, 백본 뒤, 오프셋이 모달별 | 원문 3.3절 식 7, 부록 B |
| FUTR3D | 2203.10642, CVPR 2023 워크숍 | 객체 query 의 3D 기준점을 전 센서가 공유, 센서별 오프셋 | 카메라·LiDAR·레이더 특징 | 있음(연결 뒤 MLP) | 미확인 | 검출 디코더, 값 융합 | 원문 3.2절 식 1~4 |
| DAMSDet | 2403.00326, ECCV 2024 | query 의 기준점 공유, 모달별 오프셋 | 가시광·적외선 다중 레벨 특징 | 있음 | 미확인 | 검출 디코더, 값 융합 | 원문 방법 절, 그림 5 |
| DA-Fusion | 2607.17754, ICRA 2025 | 한 모달의 query 가 상대 모달 기준점의 오프셋을 예측(양방향) | 상대 모달 특징(교차 attention 의 값) | 있음 | 미확인 | 값 교환 | 원문 식 9 |

### 표 1-B. 동결 VFM 의 합성곱 어댑터

| 선행 | arXiv 번호와 학회 | 오프셋(구조)을 무엇에서 정하는가 | 어디에 적용하는가 | 값 교환 여부 | 백본 동결 여부 | 후보와 다른 점 | 확인 방법 |
|---|---|---|---|---|---|---|---|
| Conv-LoRA | 2401.17868, ICLR 2024 | 해당 없음(다중 스케일 합성곱 전문가의 혼합) | 동결 SAM 인코더의 LoRA 병목 안 | 단일 모달 | 동결 | 변형 합성곱이 아님, 모달 간 공유 없음 | 원문 방법 절 |
| Mona | 2311.15010·2408.08345, CVPR 2025 | 해당 없음(depth-wise 3×3, 5×5, 7×7) | 동결 Swin 블록의 MSA 뒤와 MLP 뒤 어댑터 | 단일 모달 | 동결 | 같음 | 원문 방법 절 |
| Convpass, Conv-Adapter | 2207.07039(FAIA 2024), 2208.07463(CVPR 2024 워크숍) | 해당 없음 | ViT 의 합성곱 우회로, ConvNet 용 어댑터 | 단일 모달 | 동결 | 같음 | 초록 |
| SAM2 HP-Adapter | 2605.05979, ICIP 2026 게재 승인 | 자기 특징에서 DCNv2 오프셋과 변조 | 동결 SAM2 인코더 각 블록의 MLP 옆, FC 두 층 사이 DCNv2 3층 | 단일 모달 | 동결 | 오프셋 출처가 자기 특징뿐 | 원문 3.2절 |

### 표 1-C. 값이 아닌 구조를 넘기는 선행

| 선행 | arXiv 번호와 학회 | 오프셋(구조)을 무엇에서 정하는가 | 어디에 적용하는가 | 값 교환 여부 | 백본 동결 여부 | 후보와 다른 점 | 확인 방법 |
|---|---|---|---|---|---|---|---|
| GeoDINO(GeoLoRA) | 2611.36058, IEEE TGRS 게재 승인 | DSM 원자료의 쌍별 거리(공간, 고도, 거칠기)와 학습 스칼라로 만든 prior | 공유 동결 DINOv3 의 광학 패스 마지막 K 층 attention bias, 한 방향 | 그 지점에는 없음 | 동결(모달별 LoRA) | 좌표가 아닌 attention bias, 특징에서 학습한 구조가 아님, 2모달 | 원문 III-A~C 식 1~9 |
| GeoDINO(DeSCA) | 같음 | 모달별 저차원 특징에서 모달별 오프셋. 두 점 집합의 합집합에서 두 모달을 모두 샘플 | 백본 뒤 FPN 수준의 융합 | 있음(점별 모달 softmax 가중 합과 교차 attention) | 동결 | 백본 뒤, 값 융합 | 원문 III-D 식 10~18 |
| DFormerv2 | 2504.04701, CVPR 2025 | 깊이와 공간 거리로 만든 geometry prior | RGB 토큰 self-attention 의 무게, 한 방향 | 없음(깊이를 신경망으로 부호화하지 않음) | 학습(RGB-D 사전학습) | attention prior, 백본 학습 | 원문 초록, 3.1~3.2절 |
| PAP-Net | 1906.03525, CVPR 2019 | 과제 3개의 affinity 행렬을 학습 가중으로 결합, 대칭 | 각 과제 자기 특징의 확산 | 없음 | 동결 서술 없음 | 센서가 아니라 과제 사이, affinity | 원문 개요 그림 설명 |
| Mutual-structure | arXiv 없음, ICCV 2015 | 두 영상에 공통인 구조 | 공동 필터링 | 미확인 | 해당 없음 | 고전 필터 | 2차 출처(검색 요약) |

### 판정
- (a) 원리는 새롭다고 쓸 수 없다. "구조만 넘기고 값은 자기 것을 쓴다"는 가이드 필터링의 기본 원리다(DKN 1절). 샘플링 좌표로 한 선행은 S-Conv, Z-ACN, MGSnet(양방향), NLSPN 이고, 동결 VFM 안에서는 GeoDINO 가 DSM 구조를 attention bias 로만 넘긴다.
- (b) 구성은 좁은 범위로만 쓸 수 있다. 네 조건(공유 동결 VFM 블록 안의 어댑터, 전 센서 혼합에서 낸 하나의 오프셋, 센서 3개 이상의 대칭 공유, 어댑터 안에서 값을 섞지 않음)을 한 편에서 모두 갖춘 선행은 확인한 범위에서 찾지 못했다. 조건 하나씩은 선행이 있다: 혼합에서 예측(DKN, VCD, CRN, GSCNet), 상대 모달이 오프셋을 정하는 병목 잔차 가지(MGSnet), 변형 합성곱 어댑터(2605.05979), 동결 VFM 안 구조 전달(GeoDINO). 조합 주장만 가능하다.
- (c) 가장 가까운 선행은 MGSnet, GeoDINO, DKN 이다. 예상 반박: (1) 상대 모달이 오프셋을 정하는 변형 합성곱은 MGSnet 과 S-Conv 에 있고, 어댑터로 옮겼을 뿐이다. (2) 동결 DINOv3 에서 값 대신 구조를 넘기는 것은 GeoDINO 가 했다. (3) 혼합에서 오프셋을 내는 것은 DKN 과 CRN 의 방식이고 변형 합성곱 어댑터도 있다. (4) 손상된 센서도 공유 오프셋 예측에 들어가므로 격리가 아니다.
- (d) 안전한 문장:
  1. "Our adapter follows guided-sampling operators, in which the sampling locations of one stream are predicted with the help of another modality (S-Conv; MGSnet; DKN): in every block of the frozen backbone shared by all sensors, deformable-convolution offsets are predicted once from the combined bottleneck features of all sensors and reused by each sensor to aggregate its own feature map."
  2. "Prior cross-sensor adapters in frozen backbones exchange features, low-rank residuals or prompts (FuseAdapt, StitchFusion, BAT, MoBaNet), and GeoDINO injects a DSM-derived attention bias into the optical pass; to our knowledge, sharing learned sampling offsets among all sensor streams while keeping the sampled values sensor-private has not been used as an adapter for a shared frozen VFM."
- 피해야 할 주장: "값 대신 볼 자리를 공유하는 첫 방법", "새로운 변형 합성곱 어댑터", "교차 모달 안내나 다중 모달 오프셋 예측의 첫 사례", 측정 전의 "손상된 센서가 다른 흐름을 오염시키지 못한다".

### 질문 2, 3, 5
- 질문 2: 동결 ViT 어댑터의 합성곱은 흔하고(Conv-LoRA, Mona, Convpass), 변형 합성곱 병목 어댑터도 공개돼 있다(2605.05979). 따라서 연구실 미게재 DeBA 와 무관하게 이 형태는 새롭다고 쓸 수 없다. 모두 단일 모달이고 오프셋을 자기 특징에서 낸다. 오프셋을 모달 사이에 공유하는 멀티모달 어댑터는 찾지 못했다.
- 질문 3: 동결 백본 어댑터에서는 GeoDINO 만 확인했다(한 방향, 손으로 만든 attention bias). 학습된 샘플링 좌표의 공유는 찾지 못했다.
- 질문 5: 센서 손상을 통제하고 값 교환과 구조 공유를 비교한 인식 연구는 찾지 못했다. 간접 근거: MGSnet 표 3에서 추정 깊이를 4채널로 넣는 값 융합보다 깊이로 오프셋만 정하는 쪽이 6개 데이터셋 모두 MAE 가 낮다(NJUD .061 대 .047, 1회 실행). SGNet 표 IV 도 2흐름 값 융합 45.4 대 S-Conv 49.0 mIoU 다. DKN 표 8에서 커널 무게를 가이드만으로 만들면 RMSE 5.92, 두 입력으로 만들면 5.03 이다.
- 반대 근거: DKN 1절은 구조만 넘기는 고전 가이드 필터도 두 입력의 구조가 어긋나면 texture-copying 을 일으킨다고 적었다. SGNet 표 V 는 오프셋 출처가 RGB 특징이면 46.4, 깊이면 49.0 이라고 보고했다. GSCNet III-B 절은 원시 멀티모달 특징에서 낸 오프셋이 외관 차이를 변위로 오인한다고 적었다.

### 확실
- 표 1에서 확인 열이 "원문"인 항목(변환본의 식과 표를 직접 읽음, 경로와 줄은 표 2).
- 지시문의 번호 5개와 표의 학회 표기(arXiv 메타데이터와 Crossref 조회).

### 불확실
- 검색이 망라적이지 않다: 의료, 영상 복원, 2026-11 이후 arXiv, IEEE 전용 논문은 훑지 못했다.
- MM-DINO(IEEE TGRS 2026): 초록만 봤고, 초록 기준으로는 백본 뒤 학습 가중 혼합이다.
- 표에 "미확인", "초록", "2차 출처"로 적은 칸: 본문을 읽지 않았다.

## 막힘 / 판단 필요
- 제안서 4절 5단계는 어댑터 출력을 센서 사이에 주고받는다. 그 판이면 "값은 센서 전용"과 안전 문장 2를 쓸 수 없다. 교환 없는 판(제안서 토글 `SHARE: none`)을 논문 모델로 삼을지 결정이 필요하다.
- 구성 주장에는 오프셋을 센서별로 따로 내는 판(제안서의 N−기하 팔)과 값 교환 판(F 팔, FuseAdapt 식)의 손상 조건 대조와 오프셋 경로 누출 측정이 필요하다.

### 표 2. 출처와 근거 파일
변환본은 `/home/jemo/.cache/paper2md/`, PDF 는 `/home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/<번호>/`(VCD 는 `vcd_cvpr2020/`), 초록·서지 조회 원자료는 `/home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/_abs2/` 에 있다.

| 선행 | 출처 | 변환본 파일:줄 |
|---|---|---|
| GeoDINO | [arXiv 2611.36058](https://arxiv.org/abs/2611.36058) | `f3ab4fe29d0d-2611.36058.md:275`(공유 동결 인코더), `:500`(식 4~9), `:564`(식 10~18) |
| MGSnet | [arXiv 2110.04904](https://arxiv.org/abs/2110.04904) | `3b93d52d9c3c-2110.04904.md:168`(구조), `:233`(오프셋 생성), `:438`(표 3) |
| DKN | [arXiv 1910.08373](https://arxiv.org/abs/1910.08373) | `13c586ae7e1e-1910.08373.md:108`(texture-copying), `:245`(그림 2), `:853`(표 8) |
| SGNet | [arXiv 2004.04534](https://arxiv.org/abs/2004.04534) | `9e9308d31f84-2004.04534.md:303`(식 6), `:531`(표 IV), `:557`(표 V) |
| CRN | [arXiv 2304.00670](https://arxiv.org/abs/2304.00670) | `9b7505cb51f1-2304.00670.md:336`(식 7), `:811`(부록 B) |
| SAM2 HP-Adapter | [arXiv 2605.05979](https://arxiv.org/abs/2605.05979) | `a23881b8be34-2605.05979.md:139` |
| GSCNet | [arXiv 2604.26893](https://arxiv.org/abs/2604.26893) | `ac40c958ffc9-2604.26893.md:187`, `:266` |
| VCD | [CVF 공개본](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xiong_Variational_Context-Deformable_ConvNets_for_Indoor_Scene_Parsing_CVPR_2020_paper.pdf) | `ea692cbc6a6d-vcd_cvpr2020.md:318` |
| NLSPN | [arXiv 2007.10042](https://arxiv.org/abs/2007.10042) | `bd12ae924fc6-2007.10042.md:24`, `:282` |
| FUTR3D | [arXiv 2203.10642](https://arxiv.org/abs/2203.10642) | `7efd3b76d221-2203.10642.md:206` |
| PAP-Net | [arXiv 1906.03525](https://arxiv.org/abs/1906.03525) | `f0e2b45ce640-1906.03525.md:220` |
| DFormerv2 | [arXiv 2504.04701](https://arxiv.org/abs/2504.04701) | `742b106b6a9f-2504.04701.md:29` |
| SACNet | [arXiv 2406.00917](https://arxiv.org/abs/2406.00917) | `1544fef8be1d-2406.00917.md:668` |
| DA-Fusion | [arXiv 2607.17754](https://arxiv.org/abs/2607.17754) | `cf41f3e18715-2607.17754.md:194` |
| Conv-LoRA | [arXiv 2401.17868](https://arxiv.org/abs/2401.17868) | `ca4bc2353a11-2401.17868.md:90`, `:205` |
| Mona | [arXiv 2408.08345](https://arxiv.org/abs/2408.08345) | `7d5eae50cc59-2408.08345.md:173` |
| DAMSDet | [arXiv 2403.00326](https://arxiv.org/abs/2403.00326) | `ebdf76e73485-2403.00326.md:436` |
| 초록만 본 것 | [2009.09976](https://arxiv.org/abs/2009.09976), [1803.06791](https://arxiv.org/abs/1803.06791), [2108.10528](https://arxiv.org/abs/2108.10528), [1808.00150](https://arxiv.org/abs/1808.00150), [1908.01238](https://arxiv.org/abs/1908.01238), [1904.05373](https://arxiv.org/abs/1904.05373), [2007.06227](https://arxiv.org/abs/2007.06227), [1812.02898](https://arxiv.org/abs/1812.02898), [2503.06948](https://arxiv.org/abs/2503.06948), [2506.16737](https://arxiv.org/abs/2506.16737), [2207.07039](https://arxiv.org/abs/2207.07039), [2208.07463](https://arxiv.org/abs/2208.07463) | `_abs2/batch1.xml`, `_abs2/batch2.xml` |
| MM-DINO, Mutual-structure | [DOI 10.1109/TGRS.2026.3677346](https://doi.org/10.1109/TGRS.2026.3677346), [CVF ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Shen_Mutual-Structure_for_Joint_ICCV_2015_paper.html) | `_abs2/ss_mmdino.json`(초록), 원문 미열람 |
