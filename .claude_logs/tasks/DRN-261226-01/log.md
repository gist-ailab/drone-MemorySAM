# DRN-261226-01 작업 기록

## 2026-12-26 00:52 등록 (method)

- monitoring 세션의 요청을 받아 등록했다. 과거 항목 확인: `lab-plan check` 를 짧은 낱말 다섯 개(mc7near · 7x7 4센서 · P47-1 · LiDAR 지도 4센서 · projected_to_rgb_dgf)로 돌려 DRN-260926-109 · 285(P47-MUB D-1, 기각)와 DRN-261223-06 · 07 을 찾았고, 다른 점을 plan.md 2절에 적었다. `--force` 는 쓰지 않았다.
- config 를 만들었다(비교 대상과 `DATASET.PROJ_DIR` · `SAVE_DIR` 만 다름을 yaml 키 단위로 확인).
- LiDAR 단독 세 팔의 수치는 monitoring 보고값이고 이 세션은 원본(hinton `labq/eval/hn_0607_20261224`)을 확인하지 않았다.
- 로더 실측(이 PC, CPU): 새 config 의 지도 폴더(`projected_to_rgb_mc7nearL`, 링크 셋)로 val 2장 · train 1장을 읽어 RGB · event · radar 텐서가 표준 지도와 같고 LiDAR 텐서만 다르며 `projected_to_rgb_mc7near` 의 것과 같음을 확인했다. 값이 있는 LiDAR 화소 비율은 1024 입력에서 19.4% → 25.0%(val 0번), 14.7% → 20.2%(val 137번)다.
- 이 PC 의 `/mnt/SSD2/dset/MUSES/projected_to_rgb_mc7nearL/` 은 이 확인을 위해 만든 링크 폴더다(링크 셋, 자료 사본 없음).

## 2026-12-27 01:35 첫 시드 결과 판독 (method)

- drone-demo 의 학습이 끝났고(학습기 val-best 81.28, epoch 40, md5 5e09b84e…) 공식 평가가 01:29 에 정사각 · 채움 없음까지 끝났다. sonnet 에이전트가 읽기 전용으로 결과 파일을 허브로 복사했고 이 세션이 그 파일에서 값을 읽었다.
- 센서 모두 정사각 1536 = 82.87(기준 82.06 대비 +0.81), 채움 없음 82.76, 정사각 1024 82.20, LiDAR 제거 81.31, LiDAR 만 60.37, LiDAR 의 몫 +1.56(비교 대상 +0.85). 사전 기준의 "진행"에 해당한다.
- 사전 예측(82.0 ~ 82.5, 82.36 이상 3할 이하)보다 높게 나왔다. analysis.md 3절에 적었다.
- 둘째 시드 config 를 만들고(시드 20260903) 읽는 법을 plan.md 정정 절에 적었다. manager 에게 기동을 요청한다.
- 나머지 결측 칸(RGB 만 등)은 평가 중이다.

## 2026-12-27 01:38 manager 회신과 기준 둘째 시드의 값 (method)

- manager 가 둘째 시드를 대기열에 넣었다(labq ID `DRN-261226-01-s3`, 우선순위 1). 빈 RTX 5090 이 없어 drone-demo 의 첫 시드 결측 평가가 끝나면 배치된다.
- 기준 단일 패스 둘째 시드(시드 20260903, 체크포인트 epoch40_80.54, md5 3c30e2fc)의 값(manager 보고, 이 세션은 원본 미확인. 원본 amphibious `analysis_logs/sp_evals_20261201/`): 공식 val 정사각 1536 81.99 · 1024 81.80, LiDAR 제거 81.42, LiDAR 만 47.33, RGB 만 81.27, LiDAR 의 몫 +0.57. 채움 없는 값은 manager 가 재는 중이다.
- 그래서 둘째 시드의 "유지" 기준선은 81.99 + 0.30 = 82.29 다(plan.md 정정 절의 규칙). 기준 두 시드 평균은 82.03 이고 첫 시드는 그보다 +0.84 다.
- 첫 시드의 평가 결과 사본을 `ref/first_seed_eval_20261227/` 에 두었다(정사각 · 채움 없음, LiDAR 제거, LiDAR 만).
- 정리 페이지(아티팩트)에 결과를 넣었다.

## 2026-12-27 02:15 첫 시드 평가 완료, 기준 둘째 시드의 채움 없는 값 (method)

- manager 가 첫 시드의 평가 완료(02:11)와 NAS 위치를 알렸다: `analysis_logs/muses_mc7near_4s_s2_20261227/`, 체크포인트 `ckpts/muses_mc7near_4s_20261227/s2_epoch40_81.28_top1.pth`(md5 5e09b84e…).
- NAS 의 report.json 일곱 개에서 결측 칸을 읽어 analysis.md 2절에 넣었다: RGB 만 80.90, event 제거 82.92, radar 제거 82.80, event 만 41.92, radar 만 18.24. 센서별 몫은 LiDAR +1.56 · event −0.05 · radar +0.07 이다.
- 기준 단일 패스 둘째 시드(시드 20260903)의 1536: 정사각 재측정 81.99(기존 값과 일치), 채움 없음 82.00(manager 보고, 이 세션은 원본 미확인). 둘째 시드의 유지 기준은 정사각 82.29 이상이고 채움 없음 82.00 초과다.
- 둘째 시드(labq `DRN-261226-01-s3`)는 대기열에 있다.
