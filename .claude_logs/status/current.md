---
legacy_id: 01
legacy_file: 01_project_status.md
split_from: 01_project_status.md
moved: 2026-07-08
owns: [status-snapshot]
updated: 2026-09-29
---

<!-- PI:BEGIN -->
paper_target: 단일 아키텍처(ReliaDINO)로 DELIVER·MUSES·MCubeS 전 모달 융합 계열 1위 — 논문 트랙 (출처: CLAUDE.md 프로젝트 개요)
headline: DELIVER test **57.74**(A2 3시드 {58.61, 57.09, 57.52}, best 58.61, legal v2, 2026-10-27 adopt) · 24클래스 58.56 · val 미확인(시드903 69.86) · 결측 val EMM15 57.85 · MUSES test 79.29±0.71(3모달 구기록, 논문 미사용; 4모달 P39.1 79.571) · MCubeS 58.07±0.49(P39.1) (출처: 아래 ① 표 = headline.yaml)
sota_gap: DELIVER test mean **+1.04** vs DGFusion 56.7(원문 표; best +1.91) · val A2 70.17 은 StitchFusion 자기보고 70.3 아래(val 1위 주장 불가, 2026-11-02 정정) · 결측 val EMM15 +7.92 vs RMMSS 49.93 · MUSES test(4모달 P39.1) +0.07 vs DGFusion 79.5(논문 모델 A2 미측정) · MCubeS +2.17 vs StitchFusion 55.9(P39.1; FuseAdapt 57.62 가 최근접 비교군, A2 미측정) (출처: ① 표)
next_gate: ① 메인 3표 완성 — MCubeS A2 전이 DRN-261017-02 2시드(yeon 대기열) · MUSES 4모달 A2 DRN-261019-02 2시드(교사 E1M4 공식 val 후 TEACHER_CKPT) → ② ablation(L1 평가·L2·L4·L5·L6·단순 융합) + 비용표 DRN-261027-02 → ③ 논문 초고 동결 2026-11-10(DRN-261027-01, IEEE Access — user 2026-10-29 변경) · 병행: PRB-DRN-261020-01 교차 확인 DRN-261022-01 통과 시 S2 1런(이번 투고엔 미포함). A2 3시드 판정 adopt 완료(10-27)
blocker: MUSES test 제출 보류(user 2026-09-29: 4모달 논문 모델로만 — MUSES 4모달 A2 완주·공식 val 뒤 user 가 직접 제출) · 1차 투고 IEEE Access(user 2026-10-29 변경, 10쪽, 원고 _paper/ieee-access-2026/) 분석형+성능 틀 — 두 패스 학습을 제안 방법으로(구조 의존성 DRN-261029-02·03, L7 DRN-261029-01 사전등록), 2차 RA-L = Access 와 겹치지 않는 별개 논문(user 2026-11-02; 공유 LoRA·S2·MoE-LoRA 재료 보존), Access 논문 모델 = A2 센서별 LoRA 유지(L1 공유 LoRA 는 test EMM15 −0.80 으로 전환 기각 2026-11-04)
last_updated: 2026-11-02 (기준선 원문 표 값으로 정정: DGFusion 56.7·CAFuser-CAA 68.6, val 1위 철회)
<!-- PI:END -->

> **역할**: 현재 상태 스냅샷 — 네 블록(벤치 표·지금 도는 것·블로커·판정 대기)만 담는다(상한 60줄, 2026-09-18 재설계 — 감사 R2). 이력·경위는 [history-2026H2.md](history-2026H2.md), 날짜 엔트리 적층 금지.
> 헤드라인 수치 정본 = [../experiments/headline.yaml](../experiments/headline.yaml) · 판정·측정 규칙 = [../experiments/protocol.md](../experiments/protocol.md) · 판정 이력 = [../experiments/judgment-ledger.md](../experiments/judgment-ledger.md)

# 프로젝트 현황

## ① 벤치별 최선 — 표는 생성물(`tools/gen_headline_tables.py`, 멱등·`--check` 검사)

<!-- headline:begin -->
| 벤치·분할 | SOTA(1차 같은 모달 / 2차 적은 모달) | 우리 최고(값·근거·규칙·상태) | 격차 | 근거 |
|---|---|---|---|---|
| DELIVER · test | DGFusion 56.7 / 2차 MM SAM-adapter 57.35 | **57.74** · best 58.61(legal v2) — 3시드 평균(분석 문서 tasks/DRN-261018-01/analysis.md 표) · 시드별 {58.61, 57.09, 57.52} · best = 시드821 · 24클래스 평균 58.56(Q2 57.06 대비 +1.50) · 얇은 4클래스 Δ vs Q2 +3.04 · std 미기재(분석 문서에 없음) · 학습기 val-best(top1) · 유효(v2, 3시드, 40ep 스크린) | mean +1.03 · best +1.90(DGFusion 56.71) · mean +0.39 · best +1.26(MM SAM-adapter 57.35) | [DRN-261018-01 analysis.md(3시드 표, 시드903 legal)](../tasks/DRN-261018-01/analysis.md) · [DRN-261012-02 analysis.md(시드821·902)](../tasks/DRN-261012-02/analysis.md) · [lab-plan verdict DRN-261018-01 adopt 2026-10-27](../plan/plan.yaml) |
| 〃 · test | DGFusion 56.7 / 2차 MM SAM-adapter 57.35 | **56.24** ±0.42 · best 56.73(legal v2) — 3시드 평균 ± std(감시 세션 보고값) · best = 시드2(56.73) · 시드별 {55.97, 56.73, 56.03} · 24클래스 평균 56.85(std 0.36) · 얇은 4클래스 49.10(std 1.67) · 학습기 val-best(top1) · 유효(v2, 3시드) | mean −0.47 · best +0.02(DGFusion 56.71) · mean −1.11 · best −0.63(MM SAM-adapter 57.35) | [judgment-ledger 2026-09-18 확정 6건 v2 행](../experiments/judgment-ledger.md) · [카드 W38 2026-09-18 legal v2 채택 항목](../decisions/cards/2026-W38-verdicts.md) |
| 〃 · val | CAFuser-CAA 68.6 / 2차 MM SAM-adapter 69.6 | **69.51** ±0.15 · best 69.68(legal v2) / 67.89(v1 최고 시드3) — 3시드 평균 ± std(감시 세션 보고값) · best = 시드3(69.68) · 시드별 {69.39, 69.45, 69.68} · 학습기 val-best(top1) · 유효(v2, 3시드) | mean +0.72 · best +0.89(CAFuser-CAA 68.79) — 같은 4모달 계열 val 1위 · mean −0.09 · best +0.08(MM SAM-adapter 69.60) | [judgment-ledger 2026-09-18 확정 6건 v2 행](../experiments/judgment-ledger.md) |
| MUSES · test | DGFusion 79.5 / 2차 GtA 82.39 | **79.29** ±0.71 · best 79.788(MUSES 공식) — 2시드 평균 ± 표준편차 · best 단일 런 병기 · 학습기 val-best(top1) · 유효 | mean −0.21 · best +0.29(DGFusion 79.5) · best −2.60(GtA 82.39) · best −1.28(MM SAM-adapter 81.07) | [judgment-ledger 2026-09-18 행](../experiments/judgment-ledger.md) · [analysis 시드20260825 판독](../experiments/analysis/2026-09-18-muses-official-test-p39_1-seed20260825.md) |
| MCubeS · test | StitchFusion 55.9 | **58.07** ±0.49(커뮤니티 test 102장) — 3시드 {57.93, 57.67, 58.62} 평균 ± 표준편차 · 학습기 val-best(registry N4 행 표기) · 유효(1등 확정) | +2.17(StitchFusion 55.9) · +3.42(published 최고 Mul-VMamba 54.65) | [registry N4 행(yeon_mcubes_rgbadn_P39_1_rank)](../experiments/registry.md) |
| det(poongsan) | — | **0.9321**(val_det.py 재현) — ep6 · 재현 패키지 기록값 · 유효(종결 국면) | 목표 0.85 대비 +0.08 — 달성 완료 | [det 인증 문서 D1 스윕 표](../det/det-cert-D1-realtime.md) |
| MULTIAQUA | — | **82.10**(챌린지 서버) — P9 Val 93.29/Test 70.91(재제출 #16710) · P22 Val 93.42/Test 70.77(#16932) · 챌린지 제출 마스크 기준 · 유효(종료·고정) | —(챌린지 종료·고정) | [registry MULTIAQUA 표](../experiments/registry.md) |
<!-- headline:end -->

> 상태 표기 = 유효 / 보류 / 철회 / 불일치. 수치·근거·병기값은 headline.yaml 이 정본이다.

## ② 지금 도는 것

- 런·대기열·GPU 점유·ETA = [plan.md](../experiments/plan.md)(복제 금지).
- 링크: 구조·노벨티 https://claude.ai/artifact/Am5i5hF7CuPQCRuJWibNwc · 상황판 https://claude.ai/code/artifact/11924e8a-12fc-4dbc-a174-ead7259b0228 · 노션 https://app.notion.com/p/gistailab/Drone-Object-Detection-for-RGB-IR-Fusion-33d05310a165408ab0b8ec4427d1fe2c

## ③ 열린 블로커 (2026-09-29)

1. hpca100 공유볼륨 89%(여유 244G, [artifact-locations](../infra/artifact-locations.md) 2b).
2. ISSUE-036 legal 재샘플 편차 — v2 채택 완료, 래퍼 가드 등재 잔여.
3. **기준선 강건 측정 완료**(DGFusion 공식·(b) 10-01, CAFuser (b) 10-04, 61케이스): Q2 3시드가 결측·depth 부분·노이즈 축 우위, RGB 부분 축은 CAFuser (b) 와 동률.
4. ISSUE-034·035 후속 정리 대기. RGB-only 융합 크래시 수정(10-22, 스모크 통과).
5. jarvis `/ailab_mat2` 금지(sshfs 정지). lecun·jarvis GPU0 금지 09-30 해제.

## ④ 판정 현황 (판정 = "MMSAM | 생각정리" 세션, 근거 = judgment-ledger 2026-09-23~29 행)

- **2모달 교사(10-02)**: RGB+Depth 40ep legal v2 test 56.56 = 4모달 스크린 55.94 동률(Δ24 +0.36) → clean 가산 이득 0, 4모달 가치는 강건 축.
- **종료(기각)**: R1 · Q1/Q3 · E17 · R2 · P55 · **P56 A·B·C(10-04~08)** → 논문 모델 = E1 구조 + Q2 레시피 고정.
- **채택(바탕 레시피)**: Q2(두 패스 clean CE + 열화 CE + 동결 E1 교사 증류). clean Δ24 +0.41(개선 주장 안 함) · 결측 15조합 48.06 vs E1 40.01 vs DGFusion (b) 45.52·공식 가중치 31.14 · depth 부분 저하 (b) 의 절반 · RGB 부분 결측 이득 없음.
- **보류**: E1-shared(전 센서 공유 LoRA r16) — clean·강건 게이트 둘 다 통과했으나 clean 분산이 커 단독 채택하지 않음, P56-C 재료.
- **구조 안내 어댑터(SGA) · 희소 센서 트랙**(2026-12-30 17시, method = "mmsam | manuscript discussion", 상세 = [history](history-2026H2.md) 12-16 ~ 12-25 절): MUSES 4센서 ViT-L s2, 목표 1순위 = 센서가 모두 있을 때 단일 패스(공식 val 82.06, 정사각 1536)를 넘는 구조(user). ① 768 기하의 어댑터 여섯 판과 신뢰도 감독 교환은 넘지 못했다. ② DGFusion 학습 기하는 정사각 채움 평가에서 손해를 본다. 채움 없이 재면 단일 패스 768 기하 82.25 · 같은 기하 단일 패스 82.58 · 공유 안내 SGA 82.50 · 값 교환 SGA 82.81 이다(각 1시드). **MUSES 평가를 채움 없는 방식으로 통일할지 user 결정 대기**. ③ 희소 센서 입력 수정은 LiDAR 만의 점수를 올리지만(48.9 → 51.2 ~ 51.9, LiDAR 단독 모델 +3.05) 센서가 모두 있을 때의 점수와 LiDAR 의 몫은 그대로다: 값 보존 축소 81.77(DRN-261223-05) · LiDAR 에만 81.94(DRN-261224-02) · 센서별 전용 인코더 82.17(DRN-261224-03, 인코더는 꺼도 같은 점수) · 예전 7x7 지도 모델(DRN-261223-07). ④ 진행: 전용 인코더를 따로 학습해 4센서 예측에 새 정보를 더하는지 확인하는 진단 DRN-261225-01(amphibious-demo): 지금 인코더 LiDAR 단독 val 10.70 · 10.40(무작위 고정 대조 5.42), 무작위 초기화 ConvNeXt 는 두 설정 모두 발산, 사전학습 ConvNeXt 첫 시드 47.75. 서버의 두 시드 측정: 4센서 예측에 더한 이득은 모든 팔 +0.00(비중 선택), 사전학습 ConvNeXt 는 비중 학습에서 −0.31 · −0.41 → 판정 제안 닫음(tasks/DRN-261225-01/analysis.md, user 확인 대기). 결합 측정은 2층 분류기 읽기가 무효(정보 없는 대조 −1.81)여서 읽기 방식을 바꿨다(녹화 단위 5겹 · 다른 녹화 대조 · 비중 선택 wsel 과 2-파라미터 mix, develop 96e6457, 사전 기준 수정 기록). 같은 방식의 참고값: LiDAR 단독 DINOv3 예측을 4센서 예측에 더하면 +0.00, 4센서 다른 시드는 +0.53. ⑤ monitoring 측정(12-25): 센서 입력의 세부는 토큰화가 아니라 블록 6 뒤에 줄고(LiDAR 복원 R² 0.92/0.89 → 블록 24 에서 0.56/0.59), 되돌려 붙여도 블록 24 토큰의 구분력은 오르지 않는다(44.07 → 42.18). 이틀치 정리 페이지(아티팩트)를 user 에게 보고했다. ⑥ LiDAR 지도 비교(DRN-261223-06, monitoring 보고): 움직임 보정 58.55, 움직임 보정 + 점 7x7 가까운 점 우선 65.34(공식 val 1536, LiDAR 단독). 점 7x7 최댓값 팔은 학습이 무너져 비교 불가(판정 제안: 가까운 점 우선 채택). ⑦ **이 지도를 4센서 단일 패스에 넣은 DRN-261226-01 첫 시드: 공식 val 정사각 1536 82.87(기준 82.06 대비 +0.81, 채움 없음 82.76, LiDAR 의 몫 +0.88 → +1.56, 밤 네 칸 평균 +1.73, RGB 만 80.90 으로 기준 81.17 보다 −0.27, event · radar 의 몫은 그대로). 둘째 시드(20260903)도 82.83 으로 같은 시드의 기준 81.99 보다 +0.84(채움 없음 82.58 대 82.00), 미리 정한 유지 기준 충족. 두 시드 평균 82.85 대 82.02(+0.83), LiDAR 의 몫 +1.56 · +1.72, 밤 네 칸 평균 두 시드 모두 +1.7. 판정 제안 = 공식 val 기준 채택(tasks/DRN-261226-01/analysis.md 7절, user 확인 대기).** ⑧ 셋째 시드 한 쌍(DRN-261227-01)까지 세 시드: 새 지도 82.87 · 82.83 · 82.85, 기준 82.06 · 81.99 · 81.97, 평균의 차 +0.85(채움 없음 +0.54) → 채택 제안 유지. 지도 요소 분해(DRN-261227-02, 1시드): 움직임 보정만 82.11 · 점 7x7 최댓값 82.04 → 이득은 겹칠 때 가까운 점을 우선하는 규칙에서만 난다(+0.83), 클래스로는 작고 얇은 9클래스 +1.4 · 나머지 +0.3 → 닫음 제안. 둘 다 tasks/<id>/analysis.md, user 확인 대기. ⑨ **user 12-28: 지금 필요한 것은 LiDAR 입력 쪽 요령이 아니라 모델이 특징을 어떻게 받아들여야 점수가 오르는가다. 지도 쪽 후속 학습은 더 넣지 않는다.** 모델 쪽 첫 두 건: (가) LiDAR 의 몫이 들어오는 길 측정(DRN-261228-01, 학습 없음): 고해상 경로에서 LiDAR 를 빼면 새 지도 모델 82.87 → 82.47 · 기준 82.06 → 81.85, 대조 보정 뒤 고해상 경로의 몫은 0.37(전체 1.56 의 24%) · 0.13 → 주로 주 경로, 닫음 제안(tasks/DRN-261228-01/analysis.md). (나) 가까운 점 우선 모으기를 모델 안의 학습 층으로 옮긴 SPARSE_SPLAT(DRN-261228-02, develop 007b1bd3, `semseg/models/reliadino/sparse_splat.py`): 두 팔(층의 출력을 두 길 모두에 · ViT 흐름에만), 시드 20260902, 선 82.36 이상 진행 · 82.06 이하 기각. 학습 전 확인(손으로 만든 지도로 학습한 체크포인트에 다른 지도 + 고정 연산을 넣음): 표준 지도 82.48(선 82.57 에 0.09 미달, 학습 미투입) → 원인은 표준 지도에 움직임 보정이 없었던 것(손으로 만든 지도와의 유효 영역 IoU 0.88 대 0.98) → 재확인 1회: 움직임 보정 지도 + 고정 연산 82.87(손으로 만든 지도의 82.87 과 같음, manager 보고). 두 팔의 입력도 움직임 보정 지도로 바꿨고(결과 전, 같은 지도의 기준 82.11) 첫 결과(12-30 06시 반): 둘째 팔(ViT 흐름에만, RTX 5090) 82.68 = 같은 지도의 기준 대비 +0.57, 손으로 만든 지도 대비 −0.19, 진행 선 통과(시드 하나). 첫 팔(두 길 모두)의 RTX 5090 값(판정용)은 82.78 = 기준 대비 +0.67, 손으로 만든 지도 대비 −0.09, 둘째 팔 대비 +0.10(구별 폭 0.30 미만 → ViT 흐름에만 넣어도 충분). 둘째 팔의 LiDAR 의 몫 +1.28(선 +1.2 통과). 학습된 β 는 280 · 299 로 초기값 300 근처. 첫 팔의 LiDAR 의 몫 +1.50(선 +1.2 통과), 채움 없음 1536 82.77(손으로 만든 지도 82.76). 첫 시드 기준 판정 제안 = 진행(tasks/DRN-261228-02/analysis.md), 채택 여부는 둘째 시드 뒤. 같은 팔을 hinton RTX 3090 에서 따로 학습한 참고값은 82.76(5090 과 0.02 차이, 판정에 쓰지 않음). 남은 것: 둘째 시드 한 쌍(층 팔 · 같은 지도의 기준, drone-demo RTX 5090, 12-31 03시 전후 종료 예상). **event 로 넓힌 팔(DRN-261230-01, user 12-30 직접 지시 "event에도 넓힌 팔 준비해서 돌려줘")**: event 를 LiDAR 와 같은 방식(값 보존 축소 + 층, 창 3, 거리 없음)으로 처리, develop 2feeb2e6, amphibious-demo RTX 5090 에서 16:51 시작(22:40 전후 점수), 기준 82.78, 선 = 센서 모두 +0.30 또는 event 의 몫 +0.30. analysis 세션의 얕은 블록 토큰 팔(DRN-261229-01)은 82.56 으로 기각 선 82.85 아래 → method 의 판정 제안 기각(user 확인 대기). user 12-30: 비 RGB 센서 공통 구조안을 요청 → 입력 층을 모든 희소 센서로 넓히는 초안을 설명(tasks/DRN-261228-02/plan.md 8절, event 확장은 user 답 대기). DRN-261226-01(새 LiDAR 지도)은 user 가 12-30 에 직접 채택, test 제출용 zip 준비됨(monitoring). 표준 지도 팔을 돌릴지는 user 결정. **이 설계는 user 확인 전이다**(12-28 21시에 물었고 답 전에 method 권한으로 등록). analysis 세션은 겹치지 않는 다른 팔(희소 센서의 얕은 블록 토큰을 융합 입력에 더함)을 준비 중. user 결정 대기: 공식 test 제출 여부(test 용 지도는 허브 `/mnt/SSD2/muses_lidar_input_20261223/maps_mc7near_lidar_test.tar`). 보류: DRN-261223-03 · 04(DELIVER 정합 위 어댑터, user 12-24), 신뢰도 감독 수정판 DRN-261222-01 · 261221-02. 판정 확인 대기(user): 기각 제안 12(DRN-261214-02 · 261214-03 · 261216-01 · 261216-02 · 261217-01 · 261217-02 · 261218-01 · 261218-02 · 261221-01 · 261223-05 · 261224-02 · 261223-02), 채택 제안 2(DRN-261208-01 · 261221-03), 닫음 제안 5(DRN-261222-04 · 261210-02 · 261214-01 · 261223-07 · 261224-03), DRN-261222-02(축소 규칙 채택 · 인코더 닫음), 보류 2(DRN-261222-03 · 261223-01).
- **N-RGBX-T**(2모달교사, DRN-261001-02) **3레그 legal v2 전부 완료 + NAS 보존 완료**: RGB+Depth(val 68.02/test 56.56) · RGB+LiDAR(val 61.68/test 55.31) · RGB+Event(val 62.27/test 55.68). 참조(4모달 E1 스크린821, NAS ckpt로 재현) test 55.94 — RGB+Depth만 +0.62 높고 나머지 둘은 낮아 clean 가산성 반증 조건 발동(생각정리 예비판정 1ce181b). ckpt+train.log+legal로그 전부 NAS `ckpts/bengio_deliver_rgb{d,l,e}_..._20261001/`에 md5와 보존. bengio GPU 전원 반납. oracle_cond_test+E1스크린821 val leave-one-out은 yeon 완료(headroom 1.87~2.48).
- **대기열**: CAFuser (b) 재개(DRN-260926-58, 스모크 선행) → MUSES 기준선 DGFusion 공식가중치 val 재현(DRN-261001-01, 데이터 스테이징 선행).
- MUSES: PhysAug-off 공정선 3시드 공식 val 82.30±0.14. test 제출 보류(user 09-29).
- **적체 판정 완료(09-30)**: 이관분 219건 전부 lab-plan verdict 기록. 미판정 없음.- **CAFuser (b) 완료(10-04)**: clean 55.79 · 결측 15조합 46.50 · depth 부분 저하 2.6/3.1/3.5 → Q2 우위 유지(EMM·depth·노이즈), RGB 부분 축은 동률.
