# 🗺 decisions/ — MOC (Map of Content)

> 폴더 역할: **설계 제안·계획·감사 문서** — 날짜 prefix(`YYYY-MM-DD-`)로 시점 고정. 결정의 실행 결과는 status/experiments에 기록.

> 갱신 2026-08-08: P36~P49 설계 계보 8건 일괄 등록(미등록 상태였음).

| 파일 | 한줄설명 | legacy_id |
|------|----------|-----------|
| [2026-10-11-dinov3-official-seg-vs-ours.md](2026-10-11-dinov3-official-seg-vs-ours.md) | DINOv3 공식 분할(동결+SPM+extractor+M2F)과 우리 결선 대조, 얇은 객체 관련 어댑터 결함 후보 6개와 수정안 |
| [2026-10-08-paper-readiness-review.md](2026-10-08-paper-readiness-review.md) | **논문 준비도 비판 검토(gpt-6-astra)** — 아키텍처 논문으로는 거절 쪽, 방어 가능한 주장은 결측·열화 학습 레시피; Q2 200ep 보류·분리 실험 먼저; 투고처(RA-L·IROS·T-IV 도전, WACV·BMVC 보완 후), CVPR 비추천 | — |
| [2026-09-17-strategy-exploration-moe-lora-fusion-training.md](2026-09-17-strategy-exploration-moe-lora-fusion-training.md) | **성능 개선 전략 탐색(user 요청)** — MoE-LoRA(미사용, 문헌상 도입 근거 없음·"중반부터 라우팅" 일정 근거 없음)·융합 대안(시드 분산 이하)·경쟁 SOTA 해부(백본 FT·세부 특징·depth가 원천)·학습 전략. 후보 카드 E18 Lovász·E19 EMA·E17x extractor·D0 진단·E20~E22 + 사용자 결정 항목(depth 보조 감독·토큰 밀도) | — |
| [2026-09-20-p54-quality-aware-fusion-proposal.md](2026-09-20-p54-quality-aware-fusion-proposal.md) | **P54 후보 QAF(품질 인지 융합) 제안** — 합성 열화로 감독한 모달·토큰별 품질 토큰이 cross-modal attention key 를 마스킹(clean 항등 제약), 동결 E1 교사 두 패스 학습, depth-anchor·품질 조건부 잔차 LoRA 는 후속 카드. 반증 대장 대조표 + 게이트 사전 등록(G-clean ≥ −0.3 / RMM 손실 절반 / EMM ≥ 48.22 / NM 고노이즈 ≥ 15 / 치환 검정). user 검토 대기 | — |
| [2026-09-17-p53-detail-branch-proposal.md](2026-09-17-p53-detail-branch-proposal.md) | **P53 후보: 고해상도 세부 가지(Detail Branch)** — user 렌즈 결정(전 모달 융합 계열 1위)의 약점(DELIVER 시드 평균 < DGFusion)을 얇은 객체(Pole·TrafficLight·Pedestrian·Static, DGFusion 대비 −7~−15) 직격으로 메우는 제안. MODEL.DETAIL_BRANCH(기본 off), 스크린 카드 E17, 게이트 G1~G4 사전 등록 | — |
| [2026-08-18-spatial-modality-oracle-probe-proposal.md](2026-08-18-spatial-modality-oracle-probe-proposal.md) | Spatial-Modality Oracle Probe 제안 — SoftMoE 재개방의 천장 측정 (2026-08-18) (2026-09-18 MOC 일괄 등록) | — |
| [2026-08-21-p51-crossmodal-lora-coupling-proposal.md](2026-08-21-p51-crossmodal-lora-coupling-proposal.md) | P51 제안 — Cross-modal LoRA Coupling (CMLC): 인코딩-시간 결합 (2026-08-21) (2026-09-18 MOC 일괄 등록) | — |
| [2026-08-31-p52-rxdino-adaptive-amendment.md](2026-08-31-p52-rxdino-adaptive-amendment.md) | P52 개정 — RxDINO: 단일-config 자기-적응 처방 (2026-08-31) (2026-09-18 MOC 일괄 등록) | — |
| [2026-09-07-daily-cycle-experiment-cards.md](2026-09-07-daily-cycle-experiment-cards.md) | **일일 사이클 실험 카드** — 40ep 스크린 규약 + 카드 B0·E0~E10(특징 프로브·4탭·전층 LoRA·센서별 prototype·혼동쌍 margin·copy-paste·deformable 픽셀 디코더·블록 교환·부분 FT), RF-DETR 판단. §5 판정 본문은 cards/ 주 파일로 분할(2026-09-18), 상위 문서는 리다이렉트 표·최신 판정 3개 | 🟡 워커·GPU 대기 |
| [cards/2026-W37-verdicts.md](cards/2026-W37-verdicts.md) | 카드 §5 주 단위 판정 분할본(2026-09-07~09-13, 소절 20 + §5-0 러닝 로그 표), 앵커 5-NN 보존 | — |
| [cards/2026-W38-verdicts.md](cards/2026-W38-verdicts.md) | 카드 §5 주 단위 판정 분할본(2026-09-14~09-20, 소절 16), 앵커 5-NN 보존 | — |
| [2026-09-07-p52-validity-audit-and-bottleneck-program.md](2026-09-07-p52-validity-audit-and-bottleneck-program.md) | **P52 타당성 감사 + 병목 해소 실험 프로그램** — 게이트 마진 0.3 < 시드 σ, C3-adaptive 신호(train 혼동)↔병리(val→test 붕괴) 불일치, 노벨티 선행(Recall Loss·PMR/MLB) → P52.1 수정 6건; 축 0~4(측정 규약·P52.1·백본 적응 깊이 A1~A4·P50 재현+실패 진단·RGB-D fair-eval), 함수엔트로피 폐기. 딥리서치 3축 부록 | 🟡 user 검토 대기 |
| [2026-08-17-p50-map-modal-alignment-pretraining-proposal.md](2026-08-17-p50-map-modal-alignment-pretraining-proposal.md) | **P50-MAP 제안** — 모달 정렬 사전학습(pseudo-모달 stage-1, 추론 그래프 무변경). 딥리서치 3축(VLM ablation·OmniSegmentor·센서 계보) 수렴 근거, 프로브 게이트 사전 등록 | 승인 대기 |
| [2026-08-10-p49-air-asymmetric-injection-proposal.md](2026-08-10-p49-air-asymmetric-injection-proposal.md) | **P49-AIR 제안** — 비대칭 RGB-주경로 + 인코더-내부 주입(MM-SA 해부 기반), 딥리서치 3축, 게이트 사전 등록 | 승인 대기 |
| [2026-08-08-probea2-backbone-scaling-request.md](2026-08-08-probea2-backbone-scaling-request.md) | **실험 의뢰서** — ProbeA2 백본 스케일링(S+/B/L/H+, RGB 단독): 상한=표현력 천장, 하한=Swin-T 용량정합 공정성 방어. 게이트 G-A2 사전 등록 | 승인됨·배정 대기 |
| [2026-08-08-h10-readjudication-experiment-request.md](2026-08-08-h10-readjudication-experiment-request.md) | **실험 의뢰서** — H10(P48 인스턴스 감독) 재판정 미니 실험. 실행 세션이 이 문서만 읽고 기동 가능(게이트·기록처 명시) | 의뢰 등재 |
| [2026-08-08-condexpert-adapter-probe-proposal.md](2026-08-08-condexpert-adapter-probe-proposal.md) | **조건×클래스 어댑터(CEA) 방향 — oracle 프로브 선행 제안** (가칭 P49) — 상태: 제안, 프로브 게이트 대기(학습 미기동) | — |
| ~~2026-08-05-p48-instance-supervision-proposal.md~~ (🗄 archive/ 로 이동 2026-09-18) | P48 — 쿼리 경로 인스턴스 감독(Instance Supervision) 제안 — 🔴 **상태: 폐기(2026-08-06)**, 사전등록 게이트(things PQ>30) 미달(실측 22.87) | — |
| [2026-08-03-p47-mub-muses-proposal.md](2026-08-03-p47-mub-muses-proposal.md) | **P47-MUB MUSES Uni-modal Balance & 투영 밀도화** — 진단 재정의(병목=clear/day RGB under-optimization, 야간 아님). D-1 lidar projected_to_rgb_dgf 교체(비용0) + D-2 modality-laziness 억제 aux head. 게이트: val≥82.62(seed2 초과) | - |
| [2026-07-28-p46-classtransfer-recovery-proposal.md](2026-07-28-p46-classtransfer-recovery-proposal.md) | P46-CTR Class-Transfer Recovery — DELIVER SOTA 공략 제안, per-class 도메인 전이 붕괴가 지배 원인이라는 진단 기반 | — |
| [2026-07-24-p43-p45-cvpr-sota-proposal.md](2026-07-24-p43-p45-cvpr-sota-proposal.md) | **P43 PanopticDual(PQ SOTA 축)·P44 BMR(모달 재균형)·P45 FogStyle** — 딥리서치 6축 교차, MUSES PQ가 유일한 현실적 SOTA 축 판정(Codabench 실측) | - |
| [2026-07-23-p42-lidar-forcing-proposal.md](2026-07-23-p42-lidar-forcing-proposal.md) | P42 — lidar-강제(조건부 img 마스킹) + aux deep-sup 제안, MUSES 병목=비RGB 미사용(img 과지배) 진단 | — |
| [2026-07-22-p41-fusion-spectral-discrimination-proposal.md](2026-07-22-p41-fusion-spectral-discrimination-proposal.md) | P41 — Fusion Spectral Collapse: 판별 우선·조건부 개입 제안, fusion 단계 rank 붕괴 진단(양성/음성 판별 필요) | — |
| [2026-07-21-p39_1-p40-rank-rca-proposal.md](2026-07-21-p39_1-p40-rank-rca-proposal.md) | P39.1(즉시 수리)+P40(RCA-Fusion) 제안 — 저rank 압축+융합 미활용 2단 실패의 문헌 기반 처방(딥리서치 3편 교차) | — |
| [2026-07-20-p39-dual-path-compete-proposal.md](2026-07-20-p39-dual-path-compete-proposal.md) | P39 — Dual-Path Compete(DPC) 제안 — 실패-키 문서(2026-07-20) 전 키를 규칙으로 변환, 단일 아키텍처로 DELIVER·MUSES 모두 커버 | — |
| [2026-07-16-p36-novelty-critical-review.md](2026-07-16-p36-novelty-critical-review.md) | P36 노벨티 비판적 리뷰 — "무엇이 살아남고 무엇을 내려놓아야 하나", legal(val-best ckpt) 기준 정직한 수치 정리 | — |
| [2026-07-07-p33-cgmod-design.md](2026-07-07-p33-cgmod-design.md) | **P33 CG-MoD 설계** — competence-gated hard fusion + 비대칭 modality dropout. P32 per-image 진단(misalloc 51.6%, event/LiDAR competence≈16) 1:1 처방 + 관련연구 노벨티 방어(C1~C4). 상태=설계 | — (2026-07-28 회수, 구 `experiments/2026-07-07_P33_design.md`) |
| [2026-07-05-p32-seg-arch-proposals.md](2026-07-05-p32-seg-arch-proposals.md) | **P32 아키텍처 제안 5종(A~E)** — 조건 적응형 라우팅 재설계. 라우팅 실패 근본원인 R1~R4 분해 + lit-check TODO. 상태=proposal(전부 미구현) | 23 (2026-07-28 회수) |
| [2026-07-03-train-eval-optimization-audit.md](2026-07-03-train-eval-optimization-audit.md) | 학습/평가 코드 최적화 감사 (hierarchy 리팩토링 Phase D) | 20 |
| [2026-07-02-p31-redesign-proposal.md](2026-07-02-p31-redesign-proposal.md) | P31 재설계 제안 — research vault 전수 매핑 기반 (Seg core + 학습 레버 + Det 분리 트랙) | 20 |
| [2026-06-16-sam3-porting-plan.md](2026-06-16-sam3-porting-plan.md) | SAM3 RBMA 포팅 플랜 & 체크리스트 | 11 |
- [2026-09-26 P55 자기감독 모달 신뢰도 게이트 제안 초안](2026-09-26-p55-self-supervised-reliability-gate-proposal.md) — 외부 레이블 없이 leave-one-out 손실로 감독되는 토큰 게이트, Q2 위; 1단계 오라클 여유 프로브(학습 0) 선행
- [2026-09-30 P56-B·C 설계서 — modality-aware 융합 구조](2026-09-30-p56-bc-modality-aware-design.md) — B 거리 조건화 attention(거리 차이 로짓 편향)·C 센서 상태 조건부 LoRA 혼합(얕은 블록 라우터), 사전 게이트, P56-A 의존도 분석, N-RGBX 실행 위험 점검

| [2026-10-20-s2-sensorwise-mask-head-proposal.md](2026-10-20-s2-sensorwise-mask-head-proposal.md) | S2 센서별 마스크 임베딩 헤드 제안(what/where 분리, 공간 게이트 기각 근거, 약점 10건 보완 설계, 게이트 사전등록) — PRB-DRN-261020-01 |

| [2026-10-28-hires-routed-lora-plan.md](2026-10-28-hires-routed-lora-plan.md) | 고해상 신호 구동 토큰 적응 LoRA 실험 계획(프로브 → 구현 → 1시드 → 3시드, 게이트 사전등록; P56-C 재검) — PRB-DRN-261020-01 |

| [2026-12-10-cross-sensor-exchange-proposal.md](2026-12-10-cross-sensor-exchange-proposal.md) | 후보 나 제안서(개정 5) — 구조 안내 어댑터: 모든 센서의 원본을 보는 고해상 곁가지가 볼 자리(변형 합성곱의 오프셋)를 정하고 각 센서의 동결 백본 특징이 그 자리에서 자기 값만 모음. 곁가지에서 백본 쪽으로 넘어가는 것은 좌표뿐, 백본에 요구하는 것은 특징 지도뿐. 선행 조사 판정(원리는 기존에 있고 조합만 좁게 새롭다, 최근접 = ViT-Adapter 추출기 · MGSnet · AnyUp), 백본 범위 주장의 조건, 비교 팔(P · V · S-전용 · S-탭 · F), 사전 기준, 누출 측정. 미등록(user 결정 대기). 조사 보고 3건 = 2026-12-10-cross-sensor-exchange-research/ |

| [2026-12-17-sga-cross-sensor-influence-options.md](2026-12-17-sga-cross-sensor-influence-options.md) | 구조 안내 어댑터에서 한 센서가 다른 센서에 영향을 주는 두 안의 비교 — 값 교환(다른 센서의 특징을 위치별 무게로 섞어 모음) 대 세기 게이트(어댑터 잔차의 센서 축 배율). 우리 측정 · 과거 판정(H19 · H32) · 선행(FuseAdapt · CrossWeaver · ReSUL) 대조와 두 팔의 사전 기준 — PRB-DRN-261020-01 |

| [2026-12-21-sga-reliability-supervised-exchange-proposal.md](2026-12-21-sga-reliability-supervised-exchange-proposal.md) | 구조 안내 어댑터가 센서 손상에 반응하게 하는 추가 구조안 — 신뢰도를 특징 거리로 직접 감독하고 그 신뢰도로 센서 간 값 혼합을 정함, 복원 감독 팔, 기제 · 점수 기준 사전 등록, 여지 확인 0단계(user 지시 2026-12-21, 상태 = 제안) |
