## 한 일
- 지정 문서 2건과 research-2 를 먼저 읽고, 거기 있는 선행은 인용만 했다.
- PDF 14편과 캐시 7편의 변환본을 grep 으로 읽었다.
- arXiv 번호 19개는 메타데이터나 원문 표지와 모두 일치했다.
- 웹 검색 14회를 논문명과 기술 용어만으로 했다. 저장소 수정, 학습·평가 실행, 하위 에이전트 생성은 하지 않았다.

## 결과
원리는 새롭다고 쓸 수 없고, 구성은 조합으로만 좁게 쓸 수 있다.

### 표 1. 선행 대조

| # | 선행 | arXiv 번호와 학회 | 안내 신호 | 자리를 무엇에서 정하는가 | 적용 대상과 방식 | 백본 동결 여부 | 여러 모달리티 여부 | 후보와 다른 점 | 확인 방법 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ViT-Adapter 의 extractor(DINOv3 분할 어댑터는 이것만 쓴다) | 2205.08534, ICLR 2023. DINOv3 는 2508.10104 | 합성곱 곁가지 특징 | 곁가지 특징(query)의 선형 사상이 오프셋과 무게를 낸다(deformable attention) | ViT 특징을 그 자리에서 모아 곁가지 특징에 더한다. extractor 자체는 백본 특징을 바꾸지 않는다 | ViT-Adapter 는 미세조정, DINOv3 는 동결 | 단일 | 모은 값을 백본 특징 지도가 아니라 곁가지에 쓴다. 센서 공유가 없다 | 원문 3.3절 식 2~3, 3.4절과 Deformable DETR(2010.04159, ICLR 2021) 4.1절. DINOv3 는 research-1 인용 |
| 2 | FaPN(정렬 모듈 FAM) | 2108.07058, ICCV 2021 | 고해상 bottom-up 특징 | 고해상 특징과 올린 특징을 연결해 오프셋 | 2배 올린 상위 특징에 변형 합성곱을 적용하고 합산(해상도를 올린 뒤 정렬) | 학습(배치 정규화만 고정) | 단일 | 오프셋에 대상 자신의 특징이 들어간다. 백본 뒤 피라미드, 백본 학습 | 원문 3.1절 정렬 식, 그림 4 |
| 3 | SFNet(정렬 모듈 FAM) | 2002.10120, ECCV 2020 | 고해상 하위 수준 특징 | 두 수준 특징을 연결해 3×3 합성곱 두 층으로 flow | 저해상 특징을 고해상 격자로 warp(해상도를 올림) | 학습 | 단일 | 2행과 같음 | 원문 3.2절 식 1~3 |
| 4 | AlignSeg(AlignFA) | 2003.00872, TPAMI 2021 | 고해상 특징 | 두 특징을 연결해 오프셋 지도 2개 | 저해상과 고해상 특징을 각각 정렬해 합침 | 학습 | 단일 | 2행과 같음 | 원문 3.2절, 그림 2(b) |
| 5 | FeatUp(joint bilateral upsampling 판) | 2403.10516, ICLR 2024 | 고해상 RGB 영상 | 안내 영상 임베딩의 유사도와 거리만으로 커널 무게(오프셋 없음) | 동결 백본 특징을 2배씩 올림. 값은 백본 특징 | 동결 | 단일 | 해상도를 올리는 후처리, 커널 무게, 단일 센서 | 원문 3.2절 식 4~6, 6.14절 |
| 6 | JAFAR | 2506.11136, NeurIPS 2025 | 고해상 RGB 영상 | query 는 영상, key 는 영상 특징을 백본 특징으로 변조. 값 사상 없이 F̂=A·F | 동결 VFM 특징을 임의 해상도로 올림 | 동결 | 단일 | 5행과 같음. key 에 백본 특징이 들어간다 | 원문 3.1절 식 2 |
| 7 | AnyUp | 2510.12764, ICLR 2026 | 고해상 RGB 영상 | JAFAR 와 같은 구조. key 의 특징 경로를 빼도 61.97 대 62.16 mIoU | 값은 가공하지 않은 패치 특징. 인코더를 가리지 않는 업샘플 | 동결(인코더 학습 없음) | 단일 | 5행과 같음 | 원문 4절, 표 6~8 |
| 8 | LoftUp | 2504.14032, ICCV 2025 | 고해상 좌표와 RGB 값 | query 는 좌표와 RGB, key 와 value 는 저해상 VFM 특징(교차 attention) | VFM 특징을 올림 | 동결 | 단일 | 무게에 백본 특징이 들어간다. 업샘플 | 원문 3절 |
| 9 | PAC | 1904.05373, CVPR 2019 | 안내 영상 가지의 특징 또는 같은 망의 앞 층(CONV2_2) 특징 | 안내 특징 쌍의 커널을 합성곱 무게에 곱함(오프셋 없음) | 공동 업샘플(RGB 안내로 깊이·flow), 사전학습 FCN 의 CONV3_3·4_3·5_3 교체(같은 해상도, test mIoU 67.20 → 69.18) | 미세조정 | 공동 업샘플에서만 2모달, 한 방향 | 커널 무게, 백본 학습, 센서 공유 없음 | 원문 3절 식 3, 4절, 6절 표 4 |
| 10 | SAPA, FADE | 2209.12866 NeurIPS 2022, 2207.10392 ECCV 2022 | 고해상 encoder 특징 | encoder 점과 decoder 국소 영역의 유사도(SAPA), 두 특징 공동(FADE)으로 커널 | 디코더 업샘플 | 학습 | 단일 | 업샘플 커널, 대상 자신의 특징 포함 | SAPA 원문 1절, FADE 초록 |
| 11 | CARAFE, DySample | 1905.02188 ICCV 2019, 2308.15085 ICCV 2023 | 없음 | 저해상 자기 특징에서 커널(CARAFE), 오프셋 O=linear(X)(DySample) | 업샘플 | 학습 | 단일 | 안내 신호가 없다 | DySample 원문 3.1절 식 2. CARAFE 는 초록과 SAPA 1절의 서술(2차 출처) |
| 12 | ViT-CoMer(상호작용 모듈 CTI) | 2403.07392, CVPR 2024 | 합성곱 가지의 다중 스케일 특징 | 두 가지를 더한 특징의 다중 스케일 deformable self-attention | X̂=αO+X 로 ViT 에 값 주입, 단계 끝에 합성곱 가지에도 주입 | 동결 서술 없음 | 단일 | 값을 양방향으로 주고받는다 | 원문 3.3절 식 2~3 |
| 13 | SAN | 2302.12242, CVPR 2023 | 곁가지 망(CLIP 앞 층 특징을 읽음) | 곁가지가 예측한 attention bias | 동결 CLIP 뒤쪽 층에서 분류 토큰 복사본([SLS])의 attention 에 더함. 시각 토큰은 바뀌지 않는다 | 동결 | 단일 | 좌표가 아닌 attention bias. 패치 특징 지도를 고치지 않는다 | 원문 3절 식 3 |
| 14 | 안내와 값의 분리 분석 | 2611.02854, arXiv | RGB 영상 | JAFAR 와 AnyUp 의 attention 무게 | 동결 업샘플러 앞 어댑터가 분류기 출력을 고정한 채 무게만 바꿔도 이득 | 동결 | 단일 | 분석 연구, 업샘플 | 초록, I절 |
| 15 | 여러 센서 곁가지 계열: MM SAM-adapter, HAPNet, UniRGB-IR, HFIT, SLGNet | research-1 표 2, SLGNet 은 2601.02249 | RGB 와 보조 센서를 받는 합성곱 곁가지 | 해당 없음(값 주입) | 곁가지의 융합 특징을 RGB 하나만 통과하는 ViT 에 주입 | 방법마다 다름 | 2모달 | 값을 넘긴다. ViT 를 통과하는 센서가 하나다 | research-1 인용, SLGNet 은 초록 |
| 16 | MGSnet, S-Conv, DKN, GeoDINO, SAM2 HP-Adapter | research-4 표 1 | 상대 모달 특징, 깊이, 안내 영상, DSM, 자기 특징 | 왼쪽 신호에서 오프셋 또는 attention bias | research-4 표 1 참조 | GeoDINO 와 HP-Adapter 만 동결 | HP-Adapter 외에는 2모달 | 고해상 곁가지와 센서 3개 이상의 공유 오프셋이 없다 | research-4 인용 |

### 표 2. 질문 4: 백본 범위의 근거 수준

| 방법 | 주장 문구 | 보인 백본의 수와 계열 | 확인 방법 |
|---|---|---|---|
| FuseAdapt(2610.21779 v2) | "reducing dependence on a single pretrained model" | 6개: 평범한 ViT 4개(DINOv2-B·S, EVA-CLIP-B, NeCo-B)와 동결 계층형 MiT-B0·B2. 합성곱망 없음. 부록 A 가 "not arbitrary architectures" 로 한정 | 원문 표 9·10·20, 4.4절, 부록 A |
| StitchFusion(2408.01343 v2) | plain ViT, Swin, ConvNeXt 에 맞춘 설계라고 서술 | 정확도 표는 계층형 2계열(MiT-B2~B5, Swin-T·L). ConvNeXt 와 plain ViT 는 도식, 의사코드, 파라미터 수뿐 | 원문 3.2.1절, 표 1~3, 표 13. 동결 여부는 불확실(research-1) |
| MoBaNet(2603.17705) | "backbone-agnostic property" | ViT 계열 VFM 2종(SAM, DINOv2) × 크기 2개(B, L) | 원문 IV-C절, 표 I·II |
| CPAL(TCSVT 2025) | "different foundations" ablation | 5개 3계열: ViT-B·L·H, MiT-B5, InternImage(합성곱) | 원문 표 X |
| IV-tuning(2412.16654) | 미확인 | Swin-L, EVA02-L, DINOv3-L | research-1 인용. Swin-L 과 EVA02-L 행만 원문 확인 |
| FeatUp | "model-agnostic" | 정량은 ViT-S/16 하나와 SegFormer 종단 학습. 정성은 6개(DINO, DINOv2, ViT, ResNet-50, CLIP, DeepLabV3)로 합성곱망 포함. 업샘플러는 백본마다 학습 | 원문 4.2·4.4절, 6.14절 |
| JAFAR | "any feature" | 평범한 ViT 4개(DINOv2 ViT-S/14, CLIP ViT-B/16, ViT-B/16, DINO ViT-S/16). 백본마다 따로 학습한다고 한계에 명시 | 원문 4.3절, 부록 표 8, 결론 |
| AnyUp | "any vision encoder" | DINOv2 ViT-S 로 한 번 학습하고 SigLIP 2, DINOv3 ViT-S+, DeiT ViT-B, DINOv2 다른 크기에 정량 적용. ResNet 은 그림 1의 정성뿐 | 원문 5.2절 표 6·7, 그림 6 |
| LoftUp | VFM 용 | DINOv2-S/14 기본. CLIP 과 RADIO 는 부록(수치 미확인) | 원문 5절 |
| ViT-Adapter | plain ViT 용 | 평범한 ViT 4크기(T·S·B·L)에 사전학습 가중치 여러 종(DeiT, AugReg, BEiT, BEiTv2, MAE, Uni-Perceiver) | 원문 3.4절, 4절 |
| ViT-CoMer | plain ViT 용 | 평범한 ViT 4크기에 사전학습 여러 종(ImageNet-1K·22K, 멀티모달, DINOv2, BEiTv2) | 원문 결과 표 |
| FaPN, SFNet | SFNet 은 "any backbone" | 합성곱망 여러 개(ResNet-18~101, ShuffleNetV2, DF1·DF2). FaPN 은 Swin-L 추가 | 원문 4절 |

### 질문 2, 3
- 질문 2: 곁가지가 동결 백본 쪽으로 값이 아닌 신호를 넘긴 선행은 attention bias 뿐이다(SAN, GeoDINO). 오프셋을 넘기는 어댑터는 찾지 못했다.
- 질문 3: 여러 센서를 보는 곁가지(표 1의 15행)는 모두 RGB 만 ViT 에 넣고 값을 주입한다. 곁가지의 구조로 센서별 백본 특징을 고치는 선행은 찾지 못했다.

### 판정
- (a) 쓸 수 없다. 안내 신호가 자리나 커널을 정하고 값은 대상 특징이 내는 것은 PAC 식 3, FeatUp 식 4~6, JAFAR, AnyUp 에 있다. AnyUp 은 영상만으로 무게를 정해도 61.97 대 62.16 mIoU 였다(표 8). 곁가지가 낸 오프셋으로 백본 특징을 읽는 연산은 ViT-Adapter extractor 와 같다.
- (b) 조합으로만 좁게 쓸 수 있다. 다섯 요소를 한 편에 갖춘 선행은 확인한 범위에서 찾지 못했다. 요소별로는 있다: 여러 센서를 보는 곁가지, 다른 출처의 오프셋과 자기 값(MGSnet, S-Conv), 백본 계산 불변(DINOv3 어댑터, 업샘플러 계열), 통지 없는 손상 학습(GIF 등, research-2). 센서 공유 오프셋은 가까운 것(GSCNet 의 보정 재사용, FUTR3D 의 공유 기준점)만 있다.
- (c) (1) ViT-Adapter extractor(DINOv3 어댑터): "extractor 출력을 곁가지 대신 백본 특징에 더했을 뿐이다." (2) MGSnet, S-Conv: "다른 출처가 오프셋을 정하는 병목 변형 합성곱 잔차는 이미 있다." (3) AnyUp, JAFAR: "영상 곁가지가 자리를 정하고 동결 VFM 특징이 값을 내는 것은 백본 무관으로 이미 했다." 그 밖의 반박: 탭에만 붙이면 FaPN 식 백본 뒤 정렬 모듈이다. 모든 센서 원본이 곁가지에 들어가므로 손상 센서가 공유 오프셋을 흔든다.
- (d) 안전한 문장:
  1. "Following guided-sampling operators (FaPN; S-Conv; MGSnet) and image-guided feature upsamplers (JAFAR; AnyUp), our adapter predicts deformable-convolution offsets and modulation from a high-resolution side branch that sees all sensors; every sensor stream of the shared frozen backbone reuses them to re-aggregate its own features, so only sampling coordinates and modulation scalars, not feature values, pass from the side branch to the backbone."
  2. "ViT-Adapter-style models either inject side-branch features into the ViT (ViT-Adapter; ViT-CoMer; MM SAM-adapter) or only read from it (DINOv3); to our knowledge, none writes a side-branch-guided re-aggregation back to each sensor's own feature map with offsets shared by all sensors."
- 피해야 할 주장: "first", "novel", "새로운 변형 합성곱 어댑터", 실측 전의 "backbone-agnostic", 기여로서의 "백본을 바꾸지 않는다"(DINOv3 가 먼저 했다), 측정 전의 "손상이 다른 센서로 전파되지 않는다".
- (e) "여러 동결 ViT VFM 에 적용된다"는 사전학습이 다른 평범한 ViT 2개 이상에서 같은 레시피로 어댑터 유무를 3시드 대조하면 쓸 수 있다. "backbone-agnostic" 은 구조가 다른 계열을 하나 이상 더해야 한다: 동결 계층형(MiT, Swin)이나 합성곱망(DINOv3 의 ConvNeXt 증류 모델, 2508.10104 7.2절). 선행의 수준은 2~6개이고, FuseAdapt 는 6개를 보이고도 "not arbitrary architectures" 라고 적었다.

### 확실
- 표의 확인 열이 "원문"인 항목(변환본에서 식과 표를 직접 읽음), 번호와 학회 표기(arXiv 메타데이터, 원문 표지, CVF 페이지).

### 불확실
- 검색이 망라적이지 않다: 의료, 저수준 복원, 2026-11 이후 arXiv, IEEE 전용 논문은 훑지 못했다.
- FADE, CARAFE, SLGNet 은 초록이나 2차 서술만 봤다.
- StitchFusion 의 ConvNeXt 정확도는 본문 grep 에서 찾지 못했다: 그림 안 수치는 미확인이다.

## 막힘 / 판단 필요
- 기본 위치를 정해야 한다. 탭이면 "어댑터"라는 이름이 반박을 받고, 블록 사이면 "백본 계산 불변"을 쓸 수 없다.
- "값은 센서 전용"까지만 쓸 수 있다. "센서 간 격리"는 한 센서만 손상했을 때 다른 센서 특징의 변화를 측정해야 쓸 수 있다.
- 필요한 대조군: 오프셋을 자기 특징에서 내는 판, 센서별로 따로 내는 판, 곁가지 값을 주입하는 판.

### 표 3. 근거 파일
변환본은 `/home/jemo/.cache/paper2md/`, PDF 는 `/home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/<번호>/`, 초록 원자료는 `/home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/_abs3/batch1.xml`~`batch6.xml` 에 있다.

| 선행 | 변환본 파일:줄 |
|---|---|
| ViT-Adapter | `86589d28ed37-2205.08534.md:360`(extractor 식 2~3), `:382`(deformable attention 기본) |
| Deformable DETR | `0ee8b2123003-2010.04159.md:345`(오프셋과 무게는 query 의 선형 사상) |
| FaPN | `f4c603a0829e-2108.07058.md:221`, `:237` |
| SFNet | `3ed3bf612c0c-2002.10120.md:354` |
| AlignSeg | `df8161c00b30-2003.00872.md:368` |
| FeatUp | `85eafa1ac62c-2403.10516.md:296`(식 4~6), `:441`, `:1313` |
| JAFAR | `c906cf8b1831-2506.11136.md:271`(key 변조), `:296`, `:582`(한계), `:1077`(부록 표 8) |
| AnyUp | `3faf2f7beccd-2510.12764.md:232`, `:589`(표 6), `:621`(표 7), `:641`(표 8) |
| LoftUp | `5658291e6575-2504.14032.md:138`, `:532` |
| PAC | `fd4c56367753-1904.05373.md:140`(식 3), `:467`(6절), `:503`(표 4) |
| SAPA | `8f83a9d5dfed-2209.12866.md:86`, `:103` |
| DySample | `5e4c22aa47a4-2308.15085.md:86`, `:194` |
| ViT-CoMer | `bad4b8cc9248-2403.07392.md:251`(식 2), `:279` 부근(식 3) |
| SAN | `b431d0874982-2302.12242.md:303`~`:308`(식 3) |
| 2611.02854 | `6b0585d4d631-2611.02854.md:24`, `:127` |
| FuseAdapt v2 | `909fa09f4f53-2610.21779.md:474`, `:907`("not arbitrary architectures"), `:1669`(표 20) |
| StitchFusion v2 | `be598db2d3c7-2408.01343.md:337`, `:569`, `:1166`(표 13) |
| MoBaNet | `5ee08fe72e7a-2603.17705.md:521`, `:657` |
| CPAL | `f405bb1c0909-cpal.md:1246`(표 X) |
| DINOv3 ConvNeXt | `/home/jemo/.claude/jobs/b64597ad/tmp/papers_fm/2508.10104/p.txt:1757`(7.2절) |
| 선행 조사 문서 | `/mnt/HDD1/Workspace/src/Project/Drone24/detection/drone-MemorySAM/.claude_logs/decisions/2026-12-10-cross-sensor-exchange-research/research-4-shared-geometry-prior.md`, `research-1-exchange-mechanisms.md`, `research-2-nearest-prior.md` |
