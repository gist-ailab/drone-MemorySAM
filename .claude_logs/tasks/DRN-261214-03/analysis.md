판정은 이 파일이 아니라 `lab-plan verdict DRN-261214-03 --analysis .claude_logs/tasks/DRN-261214-03/analysis.md`로 기록한다.

# DRN-261214-03 · 구조 안내 어댑터(전 센서 공유 안내)를 MUSES 4센서 ViT-L 단일 패스에 붙인 판, 시드 s2 — 분석

- 작성: 2026-12-17, 세션 "mmsam | manuscript discussion"(method). 측정 = manager, test 제출 = user. 아래 값은 이 세션이 NAS 보관본의 로그에서 다시 읽은 것이다.
- 무엇을 보려던 실험인가: DELIVER ViT-B 에서 이득을 준 어댑터가 MUSES(RGB · LiDAR · event · radar)에서도 같은 시드의 단일 패스보다 공식 val 을 올리는가. 가설 = "어댑터를 붙이면 MUSES 공식 val 이 같은 시드 단일 패스보다 오른다".

## 사전 기준 대비 사실

채점: MUSES 공식 방식(native 1080×1920, val 250장), 학습기 val-best 체크포인트 `epoch40_80.36_top1`, 어댑터 파라미터 1,377,632.

| 평가 해상도 | 단일 패스 | 어댑터 판 | 차이 |
|---|---|---|---|
| 공식 val, 1024 | 81.82 | 81.34 | −0.48 |
| 공식 val, 1536 | 82.06 | 81.33 | −0.73 |
| 공식 test(user 제출, 750장), 1536 | 80.201(등록 때의 값) | 79.381 | −0.82 |
| 결측 15조합(val, 1536) | 64.67 | 65.00 | +0.33 |
| RGB 없는 7조합(val, 1536) | 45.36 | 46.65 | +1.29 |

- 반증 조건 "공식 val 이 82.06 이하면 MUSES 에서는 이득 없음": 해당한다. 두 해상도 가운데 높은 쪽이 81.34 다.
- 성공 기준 "공식 val(1024 · 1536 중 높은 쪽)이 82.06 보다 +0.5 이상": 충족하지 못한다.
- 공식 test 는 1024 판 zip 으로도 제출됐고 79.285 다.

함께 기록(기준 아님)
- 결측 표는 같은 해상도(1536)끼리만 비교한다(ISSUE-043). 12-15 ~ 16 에 이 판의 결측 이득을 +1.72 로 읽은 것은 1024 값과 1536 값의 차이였다. 경위는 `tasks/DRN-261216-01/analysis.md`.
- 평가 1024 에서는 이 판의 결측 15조합이 66.39, RGB 없는 7조합이 49.64 다. 단일 패스의 1024 결측 표는 아직 없다(manager 대기열).

## 원인 해석 (검증 여부 표시)

1. [사실] 센서가 모두 있는 입력에서 어댑터 판은 두 해상도 모두 단일 패스보다 낮고, test 도 낮다. 공식 val 의 시드 간 표준편차(과거 3시드 0.14)보다 큰 차이다. 다만 이 항목은 시드 하나다.
2. [사실] 추론 때 어댑터를 전부 끄거나 지점 하나만 꺼도 센서가 모두 있는 입력의 예측은 0.19 이하로만 바뀐다(12-16 진단). 손실은 어댑터의 출력이 아니라 함께 학습된 가중치에 있다.
3. [사실] 결측에서의 이득은 같은 해상도에서 +0.33 으로 작다.
4. [사실] 변형판 세 개(RGB 흐름 제외 DRN-261215-02, RGB 흐름 전용 DRN-261216-01, 센서별 안내 DRN-261216-02)도 같은 해상도에서 정상 입력 손실 없이 결측을 뚜렷이 올리지 못했다(`tasks/DRN-261216-01/analysis.md` 의 표).
5. [미확인] 정상 입력 손실의 원인. 어댑터가 있는 채로 학습하면 백본 쪽 저랭크 가중치와 융합부가 다른 해로 간다는 것까지만 알고, 무엇이 달라지는지는 재지 않았다.

## 판정 제안

- **기각**. 사전 반증 조건(공식 val ≤ 82.06)에 해당한다. "MUSES 에서는 이득 없음"으로 적는다.
- 판정 기록은 user 확인 뒤에 한다(역할 카드: 채택 · 기각 판단은 사용자 확인).

## 다음 결정

- 논문에서 어댑터의 자리(논문 모델의 구성요소가 아니라 비교 행 · 분석으로만 싣는 안)는 센서 간 값 교환 판(DRN-261217-01)의 결과를 본 뒤 user 가 정한다.

## 원본

- 공식 val: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/submission_muses/muses_sgaL_s2_1024_20261214/`(val_1024.log 81.34, val_1536.log 81.33, chain.log). 체크포인트 `epoch40_80.36_top1`(md5 28857970de68c119aa79d45933bc2d09, `ckpts/b200_match_20261203/`).
- 공식 test: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/submission_muses/muses_sgaL_s2_1536_20261215/official_score_20261215.txt`(79.381, zip md5 c8c13e100118b28c6442ccf6fdf6054f, user 가 붙여 준 서버 출력), `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/submission_muses/muses_sgaL_s2_1024_20261214/official_score_20261215.txt`(79.285).
- 결측 15조합(1536): 어댑터 판 `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/muses_res_check_20261217/sgaAll_emm_1536/summary.csv`, 단일 패스 `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/muses_sp_s2_robust_20261129/emm/summary.csv`.
- 단일 패스 공식 val@1024: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/muses_res_check_20261217/sp_val_1024.log`(81.82).
