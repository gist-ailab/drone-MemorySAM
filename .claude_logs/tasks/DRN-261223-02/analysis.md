판정은 이 파일이 아니라 `lab-plan verdict DRN-261223-02 --analysis .claude_logs/tasks/DRN-261223-02/analysis.md`로 기록한다.

# DRN-261223-02 · DELIVER 단일 패스를 DGFusion 과 같은 입력 처리로: 분석과 판정 제안

- 작성: 2026-12-25, 세션 "mmsam | manuscript discussion"(method). 측정은 manager 세션, 이 세션은 원본 로그(`chain.log`, `legalv2_test.log`, `legalv2_val.log`)를 읽어 대조했다.
- **판정 제안: 기각.** 사전 기준(test 가 59.56 이하이면 기각)에 해당한다(58.26). user 확인 전이라 기록하지 않았다.

## 무엇을 보려던 실험인가

DGFusion 의 DELIVER 입력 처리 한 묶음(짧은 변 512 ~ 2048 로 확대 · 축소한 512×1024 조각 학습, 센서 nearest 크기 조정, LiDAR · event 3×3 확장)을 우리 단일 패스에 그대로 적용하면 점수가 오르는지 본다(user 가 monitoring 세션에서 "우리 deliver 를 dgfusion 에 맞게 맞춰줘").

## 사전 기준 대비 사실 (DELIVER, legal v2 @1024, 시드 20260821, 학습기 val-best)

| 지표 | DGFusion 입력 처리 | 기준 단일 패스(DRN-261112-05) | 차 |
|---|---|---|---|
| **test (판정)** | **58.26** | **59.56** | **−1.30** |
| val | 68.50 | 69.76 | −1.26 |

- 진행 기준 60.56 이상, 기각 기준 59.56 이하. 기각에 해당한다.
- 평가 로그에 센서 확장과 nearest 크기 조정이 적용된 줄이 있다(manager 확인: `POINT-DILATION`, `SPARSE-RESAMPLE nearest`).
- 원본: NAS `analysis_logs/deliver_dgfmatch_sp_20261224/`.

## 해석 (검증 여부 표시)

- (확인) DELIVER 에서는 DGFusion 의 입력 처리가 우리 설정보다 낫지 않다. test · val 이 같은 크기로 내렸다.
- (미확인) 세 가지를 함께 바꿨으므로 어느 것이 내렸는지는 모른다. MUSES 에서 문제였던 평가 입력의 채움은 DELIVER(1024 정사각 영상)에는 해당하지 않는다.
- (추론) 단일 패스 3시드의 test 표준편차가 0.70 이라 −1.30 은 그 2배에 못 미친다. 다만 val 도 같은 방향 · 같은 크기라 우연으로 보기 어렵다.

## 다음 결정

- 이 설정 위에 어댑터를 얹는 두 항목(DRN-261223-03 · 04)은 user 가 12-24 에 "지금 당장 할 필요는 없어보여"라고 해 대기열에서 뺐다. 기준이 되는 이 런이 기각이므로 그대로 두는 것을 제안한다.

## 한계

- 1시드다. 결측 15조합과 클래스별 표는 재지 않았다.
