판정은 이 파일이 아니라 `lab-plan verdict DRN-261214-02 --analysis .claude_logs/tasks/DRN-261214-02/analysis.md`로 기록한다.

# DRN-261214-02 · 구조 안내 어댑터(전 센서 공유 안내)를 DELIVER ViT-L 단일 패스에 붙인 3시드 — 분석

- 작성: 2026-12-17, 세션 "mmsam | manuscript discussion"(method). 측정 = manager. 아래 값은 이 세션이 NAS 보관본의 로그에서 다시 읽은 것이다(읽지 못한 값은 그렇게 표시).
- 무엇을 보려던 실험인가: ViT-B 에서 이득(2시드 평균 val +1.74, test +0.66, 결측 15조합 test +1.10)을 준 어댑터가 논문 표에 설 크기의 백본(ViT-L)에서도 같은 시드의 단일 패스보다 높은가. 바꾼 변수는 `MODEL.SGA` 블록 하나다(plan.md).

## 사전 기준 대비 사실

채점: 학습기 val-best 체크포인트, legal v2(nearest-exact), 평가 1024, 공식 25클래스, test 1,897장 · val 2,005장. 어댑터 판의 로그는 `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=1,377,632`, `missing=0 unexpected=0`.

| 시드 | 단일 패스 test | 어댑터 test | Δtest | 단일 패스 val | 어댑터 val | Δval |
|---|---|---|---|---|---|---|
| 20260821 | 59.56 | 59.89 | +0.33 | 원본 미확인 | 70.52 | – |
| 20260902 | 58.84 | 57.50 | −1.34 | 원본 미확인 | 70.28 | – |
| 20260903 | 58.17 | 59.27 | +1.10 | 69.93 | 68.87 | −1.06 |
| 3시드 평균 | 58.86 | 58.89 | **+0.03** | 69.61(등록 때의 값) | 69.89 | **+0.28** |

- 반증 조건 "3시드 평균 Δtest < +0.3": 해당한다(+0.03). 양쪽 값 모두 원본에서 확인했다.
- 반증 조건 "3시드 평균 Δval < +0.3": 등록 때의 기준선 평균 69.61 로는 해당한다(+0.28). 다만 단일 패스 시드 821 · 902 의 val 원본(bengio `r1024_L9_*`, DRN-261112-05)을 이번에 다시 읽지 못했고 문턱과의 차이가 0.02 라, 이 조건은 확정으로 적지 않는다. 판정은 Δtest 조건만으로 정해진다(반증 조건은 "또는"이다).
- 채택 조건의 "세 시드 가운데 둘 이상에서 Δtest 양수"는 충족한다(시드 821 · 903). 나머지 채택 조건(평균 Δtest ≥ +0.3)은 충족하지 못한다.
- 결측 15조합 test · 단일 센서 결측 평균: 어댑터 판은 아직 재지 않았다(시드 821 은 12-15 에 중간에 멈춘 미완 로그만 있다). 단일 패스의 결측 15조합 test 는 50.68 · 50.21 · 48.35(평균 49.75, 시드 903 값은 원본에서 확인)다. 3시드 측정이 drone-demo 대기열의 최하위 순위로 걸려 있다. 이 축은 어느 쪽으로 나와도 반증 조건 해당 여부를 바꾸지 못한다.

함께 기록(기준 아님)
- 시드 간 범위: 단일 패스 test 1.39(58.17 ~ 59.56), 어댑터 판 test 2.39(57.50 ~ 59.89). 평균 차 +0.03 은 두 범위보다 훨씬 작다.
- 공개 벤치 키트(val 2,005장, 시드 821 만): 정상 입력 71.58 대 70.93, 결측 15조합 평균 59.51 대 59.18(+0.33), 부분 결측 r=0.5 평균 66.06 대 64.54(+1.51). 어댑터 판의 값은 원본에서 확인했고, 단일 패스의 r=0.5 값(64.54)은 이번에 다시 읽지 않았다.

## 원인 해석 (검증 여부 표시)

1. [사실] 시드별 Δtest 의 부호가 갈린다(+0.33, −1.34, +1.10). ViT-L 에서 어댑터가 정상 입력의 test 를 올린다고 볼 근거가 없다.
2. [사실] val 은 평균으로는 높지만(+0.28) 시드 903 에서는 1.06 낮다.
3. [사실] 같은 어댑터의 MUSES 판(DRN-261214-03)도 공식 val 이 같은 시드의 단일 패스보다 낮다(두 평가 해상도 모두).
4. [미확인] ViT-B 의 이득이 ViT-L 에서 사라지는 까닭은 재지 않았다. 가설: 큰 백본은 1/16 격자의 특징만으로도 구조 정보를 충분히 갖고 있어 고해상 곁가지가 더할 것이 적다.
5. [사실, 1시드] 부분 결측(r=0.5)에서는 공개 벤치 키트 기준 +1.51 이다. 결측 · 손상 쪽에만 작은 이득이 남는다는 MUSES 의 읽기(결측 15조합 +0.33)와 같은 방향이지만 시드 하나다.

## 판정 제안

- **기각**. 사전 반증 조건(3시드 평균 Δtest < +0.3)에 해당한다. 사전등록 문구대로 "ViT-L 에서는 어댑터가 이득을 주지 않는다"로 적고 논문 모델에 넣지 않는다. ViT-B 결과는 비교 행으로만 남는다.
- 판정 기록은 user 확인 뒤에 한다(역할 카드: 채택 · 기각 판단은 사용자 확인).

## 다음 결정

- 결측 15조합 test 3시드(manager 대기열, 최하위 순위)가 오면 이 문서에 덧붙인다. 판정에는 쓰지 않는다.
- 단일 패스 시드 821 · 902 의 legal v2 val 원본을 확인해 Δval 을 확정한다.

## 원본

- 어댑터 판 3시드: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/dronedemo_sgaL_deliver_20261216/sgaSideL_s{821,902,903}/legal/`(legalv2_test.log · legalv2_val.log · evalcfg.yaml · chain.log), 체인 로그 `chain_sgaSideL.log`. 체크포인트: s821 `epoch40_69.65_top1`(md5 2eaafe81fff6e2fc8da84aa66e48abae, `ckpts/dronedemo_sgaL_s821_20261215/`), s902 `epoch40_69.12_top1`(md5 04a9d83fc23092e965faf6ab9d8bc80e), s903 `epoch40_67.95_top1`(md5 43e8cfa32df59fb1bf59d8fde0118d99, 둘 다 `ckpts/yeon_sgaL_final_20261216/`).
- 단일 패스 test 3시드: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/sensdep_sp_20261212/{s821,s902,s903}/dependence.csv` 의 clean 행(59.559 · 58.8441 · 58.1744, legal v2 복원, 1024).
- 단일 패스 시드 903 의 test · val · 결측 15조합 test: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/sp_deliver_s903_eval1024_20261130/`(legalv2_test.log 58.17, legalv2_val.log 69.93, emm_test.log 48.3453).
- 공개 벤치 키트: 어댑터 판 `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/mmssb_sgaL_20261216/`(eval_20261216_145802.txt = 결측 15조합, eval_20261216_213159.txt = 부분 결측 r=0.5), 단일 패스 `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/l9_eval_txt/eval_20261130_063943.txt`(결측 15조합 평균 59.182).
