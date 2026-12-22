# DRN-261222-02 · 선행 연구 조사 — 희소 센서 전용 인코더와 동결 VFM 주입

- 작성: 2026-12-22, 조사 에이전트(Opus, 세션 "mmsam | manuscript discussion" 이 위임). 아래 본문은 에이전트 보고를 옮긴 것이다.
- 확인 수준: 각 행의 `[원문]` · `[초록]` · `[검색 요약]` · `[재인용]` 은 에이전트가 표시한 것이다. 이 세션이 직접 원문으로 다시 확인한 것은 MUSES 논문(arXiv 2401.12761v4) 부록 F.1 의 "To preserve the pixel values, we apply nearest neighbor interpolation in the random resizing operation during training" 와 "we dilate the projected points" 두 문장뿐이다. 나머지 수치는 원고에 인용하기 전에 원문을 다시 확인해야 한다.

## 1. 결론

- 대안의 골격은 이미 있다. MM SAM-adapter(arXiv 2509.10408)가 "센서 전용 CNN 인코더 → ViT-Adapter injector(deformable cross-attention) → SAM ViT-L 블록 주입" 구조를 DELIVER · MUSES 분할에 썼다. UniRGB-IR(ACM MM 2025)은 같은 injector 를 완전히 동결한 ViT 에 적외선 입력으로 붙였다. 지금 구조(동결 VFM + 센서별 LoRA + 3채널 투영)는 FuseAdapt(arXiv 2610.21779, 동결 DINOv2, MUSES · DELIVER · MCubeS)와 거의 겹친다.
- 가장 가까운 것은 MM SAM-adapter 다. 차이: SAM 을 미세조정한다(동결하면 −1.79). 보조 인코더는 투영 3채널 이미지를 받는 조밀 ConvNeXt-S 다. 보조 센서는 한 번에 하나만 받고 radar 는 제외했다.
- 남는 차별점 후보(조사에서 선행을 찾지 못함, 없다고 확인한 것은 아님): ① 유효 점만 모으는 희소 토큰화(거리와 밀도를 분리하고 빈 패치를 표시)를 동결 VFM injector 에 결합 ② radar 를 포함한 희소 센서 셋을 동결 DINO 계열 백본 하나에 동시 주입 ③ 축소 방식이 만드는 "거리 × 밀도" 오염의 정량화와 교정.

## 2. 가장 가까운 선행 연구

| 논문 | 백본 · 동결 | 센서 인코더 → 주입 | 과제 · 데이터 | 핵심 수치 | 겹치는 점 / 다른 점 | 확인 |
|---|---|---|---|---|---|---|
| MM SAM-adapter, arXiv 2509.10408 | SAM ViT-L, 기본은 미세조정 | ConvNeXt-S 2개(RGB · 보조, 투영 3ch) + 융합 → injector/extractor 4쌍(γ = 0 초기화) | 분할: DELIVER · FMB · MUSES(RGB+L 또는 RGB+E) | DELIVER test RGB-L 57.14 대 RGB 어댑터 55.98, SAM 동결 시 55.35(표 9 · 13, p.14–15). MUSES test RGB-L 81.07, RGB-E 79.92(표 6, p.11) | 구조 겹침 / 미세조정, 조밀 인코더, 2모달 한정 | [원문] |
| UniRGB-IR, arXiv 2404.17360, ACM MM 2025 | ViT-B 완전 동결 | ResNet stem 기반 다중 수용장 CNN 피라미드 → deformable cross-attention injector + gate(stage 1–3) | RGB-IR 검출 · 분할 | 채널을 쌓아 동결 ViT 에 넣는 기준선 대비 +3.0, 이어서 +4.0 mIoU(표 5, p.8) | 동결 + injector 겹침 / 조밀 IR, 희소 센서 없음 | [원문] |
| FuseAdapt, arXiv 2610.21779 | DINOv2-S/B 동결 · 공유 | 전용 인코더 없음(3ch 투영을 공유 동결 VFM 에 입력) + 센서별 Q/V LoRA, FFN LoRA 라우팅 | MUSES(F · E · L) · DELIVER · MCubeS | MUSES DINOv2-S F 74.99 → FL 76.94 → FEL 77.28(표 2, p.7), DINOv2-B FEL 80.16(App. A), split 미표기 | 지금 구조와 겹침 / 대안과는 다름 | [원문] |
| RAHF-Net, arXiv 2610.25400 | SegFormer-B2(동결 여부 미표기) | 사전 학습 Cylinder3D 특징을 카메라 평면에 투영(충돌 시 max-pool) → 디코더 전 융합 | KITTI-360 2D 분할 | LiDAR 없음 62.18, range 투영 63.12, 3D 인코더 65.76(표 3, p.7) | 희소 전용 인코더 → 2D 분할 / VFM · injector 아님 | [원문] |
| ViPT(CVPR 2023, 2303.10826) · DPLNet(arXiv 2312.00360) | RGB 모델 동결(RGB patch embed 포함) | 보조 전용 학습형 patch embed → 층 · stage 마다 prompt 가산 | RGB-D/T/E 추적, RGB-D/T 분할 | ViPT DepthTrack F 59.4 대 전체 미세조정 55.6(표 4, p.7). DPLNet 58.3 대 58.1(표 5) | 동결 + 전용 토큰화 / 희소 처리 없음, 가산 주입 | [원문] |
| Prompt Depth Anything, CVPR 2025, 2412.14015 | DA-v2 ViT-L 미세조정 | 저해상 LiDAR 를 bilinear 로 줄임 → 얕은 conv 2층 → DPT 디코더 각 scale 에 0 초기화 가산 | 깊이 추정 | ViT 내부 cross-attention 주입 L1 0.0523, ControlNet 0.0239, AdaLN 0.0197 대 디코더 가산 0.0163(표 3, p.7) | 센서 전용 인코더 겹침 / 과제가 다르고 디코더에 주입 | [원문] |

- SAM-Event-Adapter(ICRA 2024): event 전용 backbone 을 cross-attention 과 gate 로 SAM 에 붙여 RGB-E 분할. 동결 여부 미확인. [검색 요약]
- MM-SAM(arXiv 2408.09085): SAM 동결, LiDAR 4ch 전용 patch embed 와 LoRA, 출력 단계 gate 융합, 프롬프트 기반 마스크. [원문]

## 3. 희소 입력 표현 비교

| 방법 | 비교 | 수치 | 확인 |
|---|---|---|---|
| Sparsity-invariant CNN, 3DV 2017, 1708.06500 | 일반 conv / 마스크 추가 / 유효 화소 정규화 conv | Synthia 5% 희소 깊이로 분할 6.4 / 4.9 / 31.1 mIoU(표 5, p.8). KITTI MAE 0.78 / 0.79 / 0.68 m(표 4) | [원문] |
| Jaritz, 3DV 2018, 1808.00769 | 마스크 없는 일반 CNN(밀도를 바꿔 가며 학습) 대 sparse conv. 입력 연결 대 센서별 인코더 | KITTI MAE 248 대 481 mm(표 2). 분할 Synthia RGB 63.47 / 입력 연결 65.68 / 센서별 인코더 70.74, Cityscapes 50.13 / 50.10 / 57.82(표 3, p.7). 희소 깊이는 max-pool 로 줄임("일반 resize 는 0 을 섞는다", 수치 없음, p.5) | [원문] |
| MUSES 기준선 | LiDAR range · intensity · height, radar range · intensity, event ±극성 30 ms. 점 dilation, random resize 는 nearest("값 보존") | ablation 없음(App. F.1, p.21) | [원문], 이 세션 재확인 |
| RangeViT, CVPR 2023, 2301.10222 | 이미지 사전 학습 ViT 에 range image: 선형 patch embed 대 conv stem | 65.52 → 69.82(표 1). scratch 72.37 대 IN21k 74.77(표 4). ViT 동결 67.88 대 미세조정 74.77(표 6) | [원문] |
| MM SAM-adapter | SAM 동결에서 멀티모달 LoRA 대 멀티모달 injector. 센서 전용 대 공유 보조 인코더 | 53.97 대 55.35(표 9 · 13). 57.14 대 56.21(표 12) | [원문] |
| TriLICT, arXiv 2611.38897 | 센서 고유 조밀 LiDAR 영상 대 투영 XYZ 업샘플(CLFT) | 야간 74.0 대 71.0(표 IV, p.8, 구조가 달라 교란 있음) | [원문] |

- 축소 방식(bilinear 대 nearest · max · 유효 화소 정규화)을 수치로 비교한 실험은 찾지 못했다. 정성적 언급은 Jaritz 와 MUSES 기준선의 서술뿐이다.
- CAFuser 와 MUSES 기준선은 센서별로 데이터셋 전체 통계를 써서 정규화한다(CAFuser p.3). [원문, 이 세션 미확인]

## 4. MUSES · DELIVER 방법의 보조 센서 인코딩

| 방법 | 인코딩 | 센서 추가 이득 | 단일 센서 수치 | 확인 |
|---|---|---|---|---|
| MUSES 기준선(Mask2Former Swin-T) | 센서별 별도 Swin-T 4개, 투영 + dilation | PQ test: F 46.9 → +E 49.5, +R 51.3, +L 52.7, 전체 53.6(표 3, p.12) | 없음 | [원문] |
| CMNeXt(CVPR 2023) | RGB 가지 + 보조 공용 가지. LiDAR 는 range view, event 는 3ch frame(App. B) | DELIVER val RGB 57.20, +D 63.58, +E 57.48, +L 58.04, 전체 66.30 | 다모달 모델을 단일 센서로 평가: MUSES L 2.64, E 2.77 | [원문], E · L 값은 FuseAdapt 표 3 [재인용] |
| CAFuser(RA-L 2025) | 공유 Swin-T + 센서 · scale 별 MLP adapter, 3ch 투영 | MUSES PQ RGB 55.7 → +L 58.7 → +R 59.3 → +E 59.7(표 IX, split 미표기) | 없음 | [원문] |
| DGFusion(RA-L 2026) | CAFuser 구조 + dilation, dilation 없는 원본 LiDAR 로 깊이 감독 | MUSES test 79.5 대 카메라 단독 OneFormer 72.8(표 II, 레시피 다름). DELIVER test CLE 51.6 | 없음 | [원문] |
| GeminiFusion(ICML 2024) | LayerNorm 만 분리하고 가중치 공유, 3×H×W 입력 | DELIVER RGB+E 58.5, RGB+L 58.6(표 1, RGB 단독 미보고) | DELIVER L 1.70, E 1.70 | [원문], 단일 센서 값 [재인용] |
| StitchFusion(ACM MM 2025) | 공유 · 동결 백본 + 저랭크 교차 adapter | DELIVER MiT-B2 RGB-E 57.44, RGB-L 58.03, 전체 68.18(표 3) | DELIVER L 1.59 | [원문], 단일 센서 값 [재인용] |
| AnySeg(arXiv 2411.17141) | 공유 SegFormer-B0, 3ch 입력 | MUSES F 46.01, FL 51.25, FEL 51.14(표 1) | 같은 모델을 단독 평가: MUSES E 19.57, L 32.13 | [원문] |
| FuseAdapt | 2절 참조 | MUSES F 74.99 → FEL 77.28 | MUSES L 46.59, E 30.16(표 4) | [원문] |

- 단일 센서만으로 학습한 MUSES 수치는 찾지 못했다. 위 단일 센서 값은 모두 다모달로 학습한 모델에서 센서를 빼고 평가한 값이다. MAGIC · Any2Seg · MMSFormer 는 원문을 확인하지 못했다.

## 5. 부정적 증거와 한계

- DELIVER 에서 event · LiDAR 추가 이득은 +0.3 ~ 1.4, depth 추가 이득은 +6 ~ 9 다.
- MM SAM-adapter 에서도 RGB-E 55.70 이 RGB 어댑터 55.98 보다 낮다. 저자들은 DELIVER 표본의 약 97% 가 RGB 만으로 충분하다고 썼다(p.6).
- RGB 백본이 강할수록 이득이 줄어든다: FuseAdapt(DINOv2-S) 전 센서 − RGB 단독 +2.29, 고정 체크포인트 3시드에서 공유 LoRA 대비 이득 0.54(저자 스스로 편차 대비 작다고 적음, App. B). MLE-SAM 은 FEL 74.80 이 FL 75.42 보다 낮다.
- TriLICT 는 주간에 RGB 단독 대비 −0.2, 야간에만 +21.
- 전용 경로가 항상 이기지는 않는다: Jaritz 에서 일반 CNN 이 sparse conv 보다 낫다. MM SAM-adapter 에서 보조 가지를 백본과 같은 크기로 키운 대칭 구조가 55.27 로 더 나쁘다. Prompt Depth Anything 에서 ViT 내부 cross-attention 주입이 가장 나쁘다.
- 반대 방향 증거: RAHF-Net · Uhrig · RangeViT · UniRGB-IR 은 전용 인코더나 stem 이 투영 입력보다 낫다고 보고했다. 다만 모두 RGB 단독 기준선이 약하거나 과제가 다르다.
- 한계: alphaXiv 원문 위주로 확인했고 학회 최종본과 수치를 대조하지 않았다. 2026년 프리프린트는 원문 첫 쪽으로 번호와 제목을 확인했다. DPLNet 의 IROS 2024, SAM-Event-Adapter 의 ICRA 2024 는 인용 · 검색 결과 기준이다.
- TODO: event 표현 비교(EST, voxel grid 등) 원문 확인
- TODO: radar 투영 표현 비교 문헌 조사
- TODO: MAGIC · Any2Seg · MMSFormer 원문에서 인코딩 방식과 단일 센서 학습 수치 확인
- TODO: 희소 지도 축소 방식을 수치로 비교한 문헌 추가 탐색(depth completion 계열)
