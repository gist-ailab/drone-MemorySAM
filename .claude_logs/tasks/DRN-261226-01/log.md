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

## 2026-12-27 08:20 둘째 시드 판독과 채택 제안 (method)

- manager 가 08:0x 에 둘째 시드 결과를 알렸다. sonnet 에이전트가 drone-demo `labq/eval_226_01_s3/` 의 결과 파일을 읽기 전용으로 허브에 복사했고, 이 세션이 그 파일과 NAS 의 기준 둘째 시드 파일에서 값을 읽어 다시 계산했다(사본 `ref/second_seed_eval_20261227/`).
- 둘째 시드: 정사각 1536 82.83(기준 81.99, +0.84), 채움 없음 1536 82.58(82.00, +0.58), 정사각 1024 82.42, 채움 없음 1024 81.74, LiDAR 제거 81.11, LiDAR 만 58.56, LiDAR 의 몫 +1.72. 유지 기준(82.29 이상 · 채움 없음 82.00 초과)을 넘는다.
- 두 시드 평균: 정사각 1536 82.85 대 82.02(+0.83), 채움 없음 82.67 대 82.13(+0.54). 밤 네 칸 평균은 두 시드 모두 +1.7.
- analysis.md 7절에 두 시드 종합과 판정 제안(공식 val 기준 채택)을 적었다. user 확인 전이라 `lab-plan verdict` 는 하지 않았다.
- test 용 mc7near LiDAR 지도는 허브에 이미 있었다(12-23 에 train · val 과 함께 만든 750장). 묶음을 만들어 배포 폴더에 두었다(`/mnt/SSD2/muses_lidar_input_20261223/maps_mc7near_lidar_test.tar`, md5 90f9ba916b009e5b8ccedeef4c1f8604). 세 장을 열어 1080x1920 uint16 이고 값이 있는 화소가 21.7 ~ 40.4%(표준 지도 3.7 ~ 8.5%)임을 확인했다.
- 둘째 시드의 남은 결측 칸은 평가 중이다.

## 2026-12-27 08:55 둘째 시드의 결측 칸, 다음 학습 (method)

- manager 가 둘째 시드의 평가 완료(08:46)와 NAS 위치(`analysis_logs/muses_mc7near_4s_s3_20261227/`, 체크포인트 `ckpts/muses_mc7near_4s_20261227/s3_epoch40_80.95_top1.pth`)를 알렸다. report.json 일곱 개에서 결측 칸을 읽어 analysis.md 7절에 넣었다: RGB 만 80.79, event 제거 82.88, radar 제거 82.82, event 만 42.82, radar 만 18.38. 센서별 몫은 LiDAR +1.72 · event −0.05 · radar +0.02.
- RGB 만 남긴 칸은 두 시드 모두 기준보다 낮다(80.90 · 80.79 대 81.17 · 81.27).
- manager 가 세 항목(DRN-261225-01 · 261223-06 · 261226-01)의 상태를 evaluating 으로 옮겼고, 이 세션이 judging 으로 올렸다.
- drone-demo 의 RTX 5090 과 대기열이 비어 있다(08:49).

## 2026-12-27 14:55 후속 제안: 4센서에서 LiDAR 지도의 요소 분해 (등록 대기, method)

- drone-demo 의 RTX 5090 이 15:30 부터 빈다는 알림을 받고, 세 요소 가운데 무엇이 4센서 이득을 만드는지 가르는 두 팔을 준비했다: 점 7x7 최댓값(mc7max, 2026-08 의 시도가 쓴 LiDAR 지도) · 움직임 보정만(mc2). 둘 다 mc7near 팔과 `DATASET.PROJ_DIR` · `SAVE_DIR` 만 다르다.
- config: `configs/amphibious-…A2L9singlepassSRlidar_mc7max_s2_768.yaml` · `…_mc2_s2_768.yaml`. 지도 폴더는 `projected_to_rgb_mc7maxL`(lidar → `../projected_to_rgb_dgf/lidar`) · `projected_to_rgb_mc2L`(lidar → `../projected_to_rgb_mc2/lidar`), event_camera · radar 는 표준 지도의 링크다. 허브에서 로더를 돌려 두 config 모두 LiDAR 만 바뀌는 것을 확인했다(val 2장 · train 1장).
- 읽는 법(안): 공식 val 정사각 1536 에서 움직임 보정 = mc2 − 81.94, 점 크기 = mc7max − mc2, 겹칠 때의 규칙 = 82.87 − mc7max. 차이 0.30 이상이면 효과로 읽는다. 사전 예측은 mc2 82.0 ~ 82.4, mc7max 82.3 ~ 82.8. 비용은 약 13 GPU시간이다.
- **등록하지 못했다.** `lab-plan add` 가 DRN-261226-01 과의 중복으로 판정해 거부했다(근거 = 태그). `--force` 는 user 동의가 있을 때만 쓰기로 되어 있어 쓰지 않았고, 태그를 바꿔 다시 넣지도 않았다. user 에게 동의를 묻는다. 그때까지 config 는 준비만 된 상태다.

## 2026-12-27 23:25 요소 분해 두 팔의 등록 (method)

- user 의 직접 동의를 받아 DRN-261227-02 로 강제 등록했다. 계획은 `tasks/DRN-261227-02/plan.md`.
