## 한 일
- 로컬 변환본(FuseAdapt, StitchFusion, GeminiFusion)과 캐시에 있던 MM SAM-adapter, MLE-SAM, CrossWeaver, DINOv3 텍스트를 grep 으로 해당 절만 읽었다.
- arXiv 에서 12편(ViT-Adapter, HAPNet, UniRGB-IR, HFIT, ViPT, BAT, SDSTrack, DPLNet, IV-tuning, AdaptFormer, CaiT, StitchFusion v1)을 받아 `papers_routing/<번호>/` 에 저장하고 `paper2md` 로 변환해 읽었다.
- 기록에서 옮긴 arXiv 번호 8개를 원문 표지의 arXiv 스탬프와 대조했고 모두 일치했다. DPLNet 은 2312.00360, DINOv3 는 2508.10104 로 확인했다.
- FuseAdapt 는 v1(2026-10-15)과 v2(2026-11-03, NeurIPS 2026) 변환본을 diff 로 비교했다.
- StitchFusion 공개 저장소의 백본, 모델, 옵티마이저, 학습 스크립트를 받아 동결 처리가 있는지 읽었다.
- 저장소 파일 수정, 학습과 평가 실행, 하위 에이전트 생성은 하지 않았다.

## 결과
표 1은 백본 안 또는 인코더 단계에서 센서끼리 주고받는 방법이고, 표 2는 곁가지를 거쳐 ViT 흐름에 주입하는 방법이다. 표 3은 FuseAdapt 세부, 표 4는 안정화 근거다.

### 표 1. 모달 간 교환 어댑터

| 방법 | arXiv 번호 | 백본 동결 여부 | 교환 대상 | 넣는 위치 | 무게 결정 방식 | 교환의 몫(수치와 표 번호) | 확인 방법 |
|---|---|---|---|---|---|---|---|
| FuseAdapt | 2610.21779 (v2) | 동결(DINOv2-B/S, MiT 대조군도 동결) | 저랭크 잔차: 주는 센서 FFN LoRA 의 활성값을 받는 센서 FFN 의 두 지점(첫 선형층 출력, 둘째 선형층 출력)에 더함. q·v LoRA 는 센서 전용 | 모든 블록 | 받는 쪽 조건: 받는 토큰만 보는 센서별 라우터, 자기 포함 softmax, 빠진 센서는 마스크 | 교환 없음→있음: MCubeS 4센서 DINOv2-B 56.09→57.62(표 1·7), MUSES 3센서 DINOv2-S 76.38→77.28(표 2), MUSES MiT-B0 3시드 55.86±1.38→57.60±0.15, MiT-B2 67.40±0.77→70.62±0.05(표 12). DELIVER 에는 대조 행 없음(표 3) | 원문 표 |
| StitchFusion | 2408.01343 (v2) | 논문은 동결로 표기(3.2.2절, 그림 3), 공개 코드에는 동결 처리 없음 | 전체 특징: 상대 센서 특징을 r=8 병목 MLP 로 바꾼 잔차 | 모든 블록의 attention 뒤와 FFN 뒤 | 고정(게이트 없는 가산) | 교환 없음 행이 없음. 위치(MCubeS RGB-N, Swin-T): 앞 두 단계 48.46, 뒤 두 단계 49.56, 전 단계 49.72(표 4). r=1/8/64: 48.29/49.56/49.12(표 6) | 원문 표, 공개 코드 |
| GeminiFusion | 2406.01210 | 아니오(전체 미세조정, LN 을 뺀 가중치를 센서가 공유) | 전체 특징: 같은 위치 상대 토큰의 value | 모든 층(MiT-B3 는 28층) | 주는 쪽 내용 포함: 두 센서 토큰을 함께 보는 관계 판별기와 층별 학습 노이즈로 자기·상대 2항 softmax | NYUDv2: 없음 53.3, 화소 단위 교차 attention 55.4, 노이즈 추가 56.3, 판별기 추가 56.8(표 9). 마지막 k 층만: 1층 55.1, 4층 56.1, 28층 56.8(표 8) | 원문 표 |
| CrossWeaver | 2604.02948 (v2) | 미확인(본문에 동결 서술 없음, MiT-B0) | 전체 특징: 상대 센서 토큰의 교차 attention 메시지 | 4단계 전부, attention 뒤와 FFN 뒤 | 주는 쪽 내용 포함: 센서 전역 가중, 토큰 신뢰도, 받는 토큰과 메시지의 코사인 일치 게이트, 출처 softmax | MCubeS 4센서: 전 단계 48.76, 한 단계만 46.65~47.47(표 4). 교환 블록 제거는 표 3에 47.41, 본문에 4.37 하락으로 서로 다르게 적힘 | 원문 표(표와 본문 불일치) |
| MLE-SAM | 2412.04220 | 동결(SAM2 Hiera, 센서별 q·v LoRA) | 백본 안 교환 없음. 인코더 뒤 FPN 특징을 센서 단위로 선택 | 인코더 뒤 3개 수준 | 주는 쪽 내용: 센서별 공간 평균 특징, 선형층, softmax, top-k | DELIVER 4센서: 균등 평균만 61.87, 선택만 58.35, 둘 다와 보조 헤드 64.08(표 V) | 원문 표 |
| DPLNet | 2312.00360 | 동결(MiT-B5), 디코더는 학습 | 프롬프트: RGB 특징과 보조 프롬프트를 병목으로 섞어 RGB 흐름에 더함. 백본 통과는 RGB 하나 | 4단계 전부, 추가로 각 self-attention 층에 학습 토큰 교차 attention | 고정 가산 | NYUDv2: 프롬프트 생성기를 단순 가산으로 바꾸면 58.3→57.4(표 5). 1단계만 57.6, 4단계만 57.3, 전 단계 58.3(표 6a·6b) | 원문 표 |
| ViPT | 2303.10826 | 동결(OSTrack ViT-B, 헤드 포함) | 프롬프트: 보조 센서에서 RGB 흐름으로 한 방향, 768→8 병목 | 12층 전부(얕은 변형은 입력 1곳) | 고정 가산(프롬프트 안에서 받는 쪽 spatial softmax 강조) | LasHeR 성공률: RGB 전용 41.2, 입력 1곳 47.9, 전 층 52.5. DepthTrack F 52.9/56.4/59.4(표 4). 블록 수가 늘수록 상승(그림 8, 수치는 읽지 않음) | 원문 표 |
| BAT | 2312.10611 | 동결(가중치 같은 이중 흐름, 헤드 포함) | 전체 특징: 상대 흐름 토큰을 선형 3층 병목으로 바꾼 잔차, 양방향이 어댑터 하나를 공유 | 12층 전부, attention 단계와 MLP 단계 | 고정 가산 | LasHeR 정밀도/성공률: 어댑터 없는 이중 흐름 52.2/42.8, 한 방향 69.0/55.4 와 68.5/54.8, 양방향 70.2/56.3(표 2). 층 1개 61.4~61.6, 1~4층 65.2, 5~8층 68.6, 9~12층 66.4, 12층 전부 70.2(표 3) | 원문 표 |
| SDSTrack | 2403.16002 | 동결, 어댑터만 학습 | 전체 특징: 동결 self-attention 을 상대 센서 토큰에만 걸리게 마스크해 재사용 | 3·6·9·11번째 블록(4.3절 표기) | 주는 쪽 내용을 보는 attention | LasHeR 정밀도/성공률: 동결 기준선 0.492/0.398, 추출 경로 어댑터만 0.632/0.506, 융합 블록 어댑터만 0.650/0.520, 둘 다 0.665/0.531(표 6). RGB 를 뺀 평가의 정밀도: ViPT 0.306, SDSTrack 0.538(표 4) | 원문 표 |
| IV-tuning | 2412.16654 (v5) | 동결(Swin-L, EVA02-L, DINOv3-L) | 프롬프트: 적외선에서 가시광 흐름으로 한 방향 | 모든 층 | 고정 가산 | MFNet Swin-L: 적외선 없는 변형 56.82, 전체 60.44(표 VIII). DINOv3-L: 전체 미세조정 59.06, 동결과 프롬프트 60.14(표 VII) | 원문 표 |

### 표 2. 곁가지와 injector 계열(추가 조사 항목)

| 방법 | arXiv 번호 | ViT 통과 입력 | 백본 동결 여부 | 보조 센서가 ViT 흐름에 들어가는 방식 | injector 초기화와 위치 | ablation 수치(표 번호) |
|---|---|---|---|---|---|---|
| ViT-Adapter | 2205.08534 | RGB 하나(단일 모달) | ablation 은 전체 미세조정 | 합성곱 곁가지(SPM), injector(교차 attention), ViT 블록, extractor 순서 | 학습 벡터 γ∈R^D 를 0으로 초기화(3.3절 식 1). ViT 를 N=4 블록으로 나눠 각 블록 입력에 injector, 출력에 extractor(3.1절) | COCO Mask R-CNN 1×, ViT-S 박스/마스크 AP: 기준 40.2/37.1, 곁가지 단순 가산 41.6/38.0, injector 추가 42.6/38.8, extractor 추가 44.7/39.9(표 6 왼쪽). 상호작용 횟수 0/1/2/4/6: 박스 AP 40.2/43.2/43.9/44.7/44.7(표 6 오른쪽). ADE20K ViT-L: 동결 49.0, 전체 미세조정 52.9(표 11) |
| DINOv3 | 2508.10104 (v1) | RGB 하나 | 동결 | injector 를 빼고 extractor 만 사용(10·20·30·40층 특징) | 해당 없음 | 수치 비교 없음. 근거 문장은 6.3.2절과 부록 D.10 |
| MM SAM-adapter | 2509.10408 | RGB 하나(SAM ViT-L) | 기본은 미세조정(층별 lr 감쇠 0.9) | RGB 와 보조 센서를 각각 ConvNeXt-S 에 넣고 융합한 특징을 injector 와 extractor 4쌍으로 주고받음 | γ 를 0으로 초기화(3.1.3절 식 1), 4블록 | DELIVER test RGB-LiDAR 전체/RGB 쉬운 분할/RGB 어려운 분할: 어댑터 없음 53.32/54.28/35.57, RGB 곁가지 55.98/57.07/37.93, LiDAR 곁가지 54.90/55.49/44.06, 융합 곁가지 57.14/57.75/45.46(표 9). SAM 동결 55.35/56.00/43.30(표 13). 곁가지 융합을 단순 가산으로 56.09/56.66/45.53(표 11) |
| HAPNet | 2404.03527 | RGB 하나(BEiTv2-B) | 미세조정(층별 lr 감쇠 0.9) | RGB 와 열화상을 가중치 공유 ConvNeXt 에 넣어 합산, injector(GLCA), ViT 블록, extractor(CCG) 순서 | 학습 계수 κ(초기값 미기재), 4블록 | MFNet: 합산만 57.9, injector 만 59.1, extractor 만 58.0, 둘 다 60.9(표 7). ViT 입력이 RGB 60.9, RGB+열화상 58.9, 열화상 58.1(표 5). 두 센서 모두 BEiTv2 통과 33.7~35.0(표 8) |
| UniRGB-IR | 2404.17360 | RGB 하나(ViT-B, COCO 사전학습) | 동결 | RGB 와 적외선을 합성곱 특징 풀에 넣고 injector(SFI)로 주입, 직전 주입 특징과 게이트로 섞음. extractor 없음 | 초기화 미기재. 단계 1~3의 시작 지점 | FLIR mAP/PST900 mIoU: 입력을 쌓아 넣기 38.5/75.8, 곁가지 단순 가산 41.2/78.8, injector 44.1/82.8(표 5). injector 를 단계 1만 41.7, 1~2 43.3, 1~3 44.1, 1~4 42.7(표 6) |
| HFIT | 2502.06219 (v1) | RGB 하나(DINOv2-L 등) | 동결(서론 서술) | RGB 와 상대 깊이를 EfficientNet 이중 곁가지에 넣어 합산, 양쪽 신뢰도로 재보정한 뒤 injector, 게이트 통합 | 학습 벡터 γ(초기값 미기재), 4블록 | 곁가지 입력이 RGB 83.07, 깊이 83.85, RGB+상대 깊이 84.22(표 III). 재보정 없음 82.83, ViT 쪽 신뢰도만 82.98, 깊이 쪽 신뢰도만 83.14, 둘 다 84.01(표 V). 게이트 없음 82.36, 있음 84.11(표 VI). 데이터셋 표기 없음 |

### 표 3. FuseAdapt 세부(v2 번호, 괄호는 v1 번호)

| 항목 | 내용 |
|---|---|
| 라우터 g 구조와 입력 | 센서마다 전용 라우터. 입력은 받는 센서의 토큰 특징(차원 d), 출력 크기는 학습 센서 수. 선형층 하나가 점수를 내고 둘째 선형층과 softplus 가 학습 가우시안 노이즈를 더하는 noisy gating. top-k 와 부하 균형 손실 없음(식 5, 부록 H) |
| 적용 범위 | 모든 블록. 삽입 간격 1/2/3층마다: 57.62/56.38/55.87, 없음 51.16(표 18, v1 표 17). LoRA 전체의 간격이라 교환만의 몫은 아님 |
| rank | 8(DELIVER, MCubeS), 4(MUSES). r=0/4/8/16: 51.16/55.86/57.62/57.03(표 17, v1 표 16) |
| 학습 파라미터 | MCubeS ViT-B: 어댑터 없음 9.57M, 센서별 어댑터 13.86M, 교환 포함 14.01M(표 1). MUSES ViT-S: 3.22M, 3.29M(표 2). 센서 하나 추가당 1.11M(DINOv2-B, r=8), 0.29M(DINOv2-S, r=4)(부록 H) |
| 어디서 교환하는가(표 7, 시드 3407, MCubeS DINOv2-B / MUSES MiT-B0) | 공용 어댑터(Shared) 54.69/53.56, 센서별 어댑터와 교환 없음(Separate) 56.09/54.31, Dense-feature routing(q·v 는 전용, FFN 완전 특징을 교환) 55.08/55.94, All-path routed LoRA(q·v 잔차까지 교환) 55.74/56.17, FuseAdapt 57.62/57.54. 정의는 4.4절과 부록 A |
| 라우팅 방식(표 19, v1 표 18, MCubeS 4센서) | 없음 56.09, 균등 평균 56.43, 공유 라우터 57.24, 센서별 라우터 57.62. 희소 MoE 식 LoRA 54.94(부록 F.2) |
| 융합 대조(표 11) | 동결 특징 평균 51.16, 연결 52.42, 토큰 attention 융합 52.79, 센서별 LoRA 와 로짓 평균 54.55, Shared 54.69, Separate 56.09, FuseAdapt 57.62 |
| 다시드(표 12, v2 에서 추가) | Separate 대 교환 포함의 3시드는 MiT 에만 있음(표 1 행). DINOv2 는 Shared 대 교환 포함만: MCubeS 54.52±0.29 대 57.41±0.27, MUSES DINOv2-S 76.63±0.43 대 77.17±0.38 |
| 손상 조건(표 14, DELIVER 4센서) | 평균 67.36 대 Any2Seg 67.19. 야간 66.44 대 67.25, 저노출 61.39 대 65.69 |

### 표 4. 중간 흐름 잔차의 안정화 근거

| 방법 | 원문 근거 | 수치 |
|---|---|---|
| 0 초기화 스케일 벡터 | ViT-Adapter 3.3절 식 1("특징 분포를 급격히 바꾸지 않기 위해"), MM SAM-adapter 3.1.3절 식 1 | 비교 ablation 없음 |
| LoRA 의 B=0 초기화 | FuseAdapt 부록 G(A 는 작은 가우시안, B 는 0) | 없음 |
| up-projection 0 초기화와 작은 스케일 | AdaptFormer(2205.13535) 4.1절: down 은 Kaiming, up 가중치와 bias 는 0, "항등에서 멀어지면 학습이 불안정" | 스케일 0.01/0.05/0.1/0.2: 53.44/58.85/59.02/58.89(표 3c, SSv2). 병렬 59.02 대 직렬 58.17, 1~6층만 50.48, 7~12층만 57.99(표 3b) |
| 작은 잔차 계수 | CrossWeaver 3.3절: 계수 2×10⁻² 로 초기화 | 없음 |
| 주입 전 양쪽 LayerNorm | ViT-Adapter 식 1, HAPNet 식 1, UniRGB-IR 식 2 | 없음 |
| 출처 무게의 softmax 정규화 | FuseAdapt 식 5 | 균등 평균 56.43 대 학습 라우팅 57.62(표 19) |
| LayerScale | CaiT(2103.17239) 2절: ε=0.1(깊이 18 이하), 1e-5(24), 1e-6(그 이상) | 처음부터 학습하는 ViT 의 근거라 간접 |
| 0 이 아닌 초기화 사례 | ViPT 구현 세부: 프롬프트 블록을 Xavier uniform 으로 초기화하고 동결 백본에서 학습 | 표 1 ViPT 행 |

### 확실
- 표 1~4의 수치와 식은 모두 원문 변환본에서 직접 읽었다(grep 으로 표와 식 위치 확인, 표 번호 병기).
- FuseAdapt 라우터의 입력은 받는 센서의 토큰뿐이고 주는 센서의 내용은 보지 않는다(식 5, v2 변환본 249행과 1635행).
- FuseAdapt 는 v2 에서 부록 표 번호가 하나씩 밀렸고 3시드 표 12가 추가됐다(v1·v2 diff). 기록의 "표 18 부근"은 v2 의 표 19다.
- ViT-Adapter 의 injector 는 0으로 초기화한 학습 벡터 γ 를 곱해 더하고, ViT 를 4등분한 각 블록의 입력에 들어간다. 몫은 injector +1.0 박스 AP, extractor +2.1 박스 AP 다(3.1절, 식 1, 표 6).
- DINOv3(arXiv:2508.10104v1)는 injector 를 뺐고 이유를 두 곳에 적었다. 6.3.2절(26쪽): "In order to avoid altering the backbone features, we further modify the original ViT-Adapter architecture by removing the injector component." 부록 D.10(65쪽): "First, to ensure that our backbone remains frozen and its activations are not altered, we remove the injector component of the ViT-Adapter." 넣은 경우와의 수치 비교는 원문에 없다(injector 검색 결과 2건뿐).
- MM SAM-adapter, HAPNet, UniRGB-IR, HFIT 는 모두 ViT 에 RGB 하나만 통과시키고 보조 센서는 합성곱 곁가지로만 넣는다(각 방법 절 확인).
- StitchFusion 공개 코드는 모든 파라미터를 같은 lr 6e-5 로 학습하고 동결 코드가 없다(optimizers.py, train_mm.py 열람, 실행은 하지 않음).

### 불확실
- StitchFusion 논문 수치가 동결 설정인지 미확인이다: 논문 표기와 공개 코드가 다르다.
- CrossWeaver 는 표 3과 본문의 하락폭이 어긋나고 동결 여부 서술이 없다.
- FuseAdapt 라우터가 블록마다 따로인지, 두 주입 지점이 같은 무게를 쓰는지, 노이즈가 추론에도 쓰이는지, 라우터 초기화는 원문에 서술이 없다.
- FuseAdapt 의 저노출 열세(표 3)가 받는 쪽 조건 라우팅 탓이라는 것은 이 보고의 추정이다: 원문에 원인 분석이 없다.
- BAT, ViPT, SDSTrack, IV-tuning 의 기준선은 어댑터 학습이 없는 구성이라 교환의 몫과 학습의 몫이 분리되지 않는다.
- HAPNet 의 이중 BEiTv2 33.7~35.0 은 원인 분석이 없어 센서마다 ViT 를 통과시키는 구조의 반증으로 쓰기 어렵다.
- HFIT 는 ablation 데이터셋과 γ 초기값이 본문에 없고, HAPNet κ, UniRGB-IR 주입 초기화, SDSTrack 스케일 값도 미기재다.
- 센서마다 ViT 를 통과시키면서 공유 곁가지를 중계로 쓰는 선례는 확인한 범위에서 찾지 못했다: 전수 조사가 아니다.
- 0 초기화와 다른 초기화를 직접 비교한 ablation 은 모달 간 교환 어댑터에서 찾지 못했다.
- 대부분의 ablation 은 1시드이거나 시드 수가 적혀 있지 않다. MoT 와 2503.18445 는 다시 확인하지 않았다.

## 설계 함의
1. 교환 대상은 FFN 저랭크 잔차로 좁히고 q·v 어댑터는 센서 전용으로 둔다: 동결 DINOv2-B 에서 완전 특징 교환 55.08 과 q·v 잔차까지 교환 55.74 는 교환 없음 56.09 보다 낮았다(표 3 "어디서 교환" 행, 1시드).
2. 교환의 몫은 동결 DINOv2 계열에서 0.5~1.5 mIoU 이므로 성공 기준과 시드 수를 그 크기에 맞춘다: +1.53 과 +0.90 은 1시드이고, 교환 없음과의 3시드 비교는 MiT 에만 있으며 그 기준선의 표준편차가 1.38 이다(표 1 FuseAdapt 행, 표 3 다시드 행).
3. 무게는 주는 쪽 내용이나 양쪽 일치도를 함께 보게 하고 균등 경로를 남긴다: 받는 쪽만 보는 FuseAdapt 는 저노출에서 4.30 뒤졌고, 주는 쪽이나 양쪽을 보는 무게는 +0.5 와 +1.18 이 보고됐으며, 선택만 쓰면 균등 평균보다 3.52 낮았다(표 3 손상 조건 행, 표 1 GeminiFusion·MLE-SAM 행, 표 2 HFIT 행).
4. 넣는 위치는 전 블록이 가장 높고, 일부만 고르면 중간과 후반이 앞쪽보다 낫다: BAT 5~8층 68.6 대 1~4층 65.2, StitchFusion 뒤 단계 49.56 대 앞 단계 48.46 이고, UniRGB-IR 은 마지막 단계 주입에서 44.1 이 42.7 로 내려갔다(표 1 BAT·StitchFusion 행, 표 2 UniRGB-IR 행).
5. 곁가지 중계안은 0 초기화 스케일의 injector 로 시작하되 자체 검증이 필요하다: injector 이득 +1.0 박스 AP 와 +1.2 mIoU 는 백본을 미세조정한 조건이고, 동결 조건에서 injector 를 단순 가산과 비교한 실측은 UniRGB-IR 하나이며, RGB 중심 한 방향 구조는 RGB 손실에 약했다(표 2 전 행, 표 1 SDSTrack 행).

## 막힘 / 판단 필요
- FuseAdapt 를 인용할 판을 정해야 한다. 이 보고는 v2 번호로 적었고 v1 번호는 표 3에 병기했다.
- StitchFusion 을 동결 백본의 근거로 인용하려면 저자 확인이 필요하다. 이 보고는 보수적으로 동결 근거에서 제외했다.

## 근거 파일
- PDF 와 StitchFusion 코드 사본: `/home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/` (논문별 하위 폴더, `stitchfusion_code/`)
- FuseAdapt v2 변환본: `/home/jemo/.cache/paper2md/909fa09f4f53-2610.21779.md:249` (식 5~7), `:547` (표 7), `:982` (표 12), `:1057` (표 14), `:1635` (라우터), `:1657` (표 19). v1 은 `/home/jemo/.cache/paper2md/e12d6a99ff6e-2610.21779.md`
- DINOv3: `/home/jemo/.claude/jobs/b64597ad/tmp/papers_fm/2508.10104/p.txt:1436`, `:3606`
- ViT-Adapter: `/home/jemo/.cache/paper2md/86589d28ed37-2205.08534.md:350` (식 1), `:628` (표 6)
- 그 밖의 변환본(같은 폴더): `91a617d4513d-2404.03527.md`(HAPNet), `1f7314b5d110-2404.17360.md`(UniRGB-IR), `570332f18fb3-2502.06219.md`(HFIT), `f526fef6977a-2509.10408.md`(MM SAM-adapter), `1f3834ba100e-2303.10826.md`(ViPT), `cfca2a05e493-2312.10611.md`(BAT), `e23846276718-2403.16002.md`(SDSTrack), `8505ffbd130f-2312.00360.md`(DPLNet), `789d0aa31faf-2412.16654.md`(IV-tuning), `aa229e32ef85-2205.13535.md`(AdaptFormer), `b364cdb02d18-2103.17239.md`(CaiT), `0e336be1521e-2604.02948.md`(CrossWeaver), `efab6f4e7735-2412.04220.md`(MLE-SAM), `be598db2d3c7-2408.01343.md`(StitchFusion v2), `67410c502976-2406.01210.md`(GeminiFusion)
- StitchFusion 코드 근거: `/home/jemo/.claude/jobs/f00bac8d/tmp/papers_routing/stitchfusion_code/semseg_optimizers.py:7`, `getting_start_train_mm.py:92`
