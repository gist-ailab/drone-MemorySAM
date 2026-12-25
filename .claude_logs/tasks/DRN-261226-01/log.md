# DRN-261226-01 작업 기록

## 2026-12-26 00:52 등록 (method)

- monitoring 세션의 요청을 받아 등록했다. 과거 항목 확인: `lab-plan check` 를 짧은 낱말 다섯 개(mc7near · 7x7 4센서 · P47-1 · LiDAR 지도 4센서 · projected_to_rgb_dgf)로 돌려 DRN-260926-109 · 285(P47-MUB D-1, 기각)와 DRN-261223-06 · 07 을 찾았고, 다른 점을 plan.md 2절에 적었다. `--force` 는 쓰지 않았다.
- config 를 만들었다(비교 대상과 `DATASET.PROJ_DIR` · `SAVE_DIR` 만 다름을 yaml 키 단위로 확인).
- LiDAR 단독 세 팔의 수치는 monitoring 보고값이고 이 세션은 원본(hinton `labq/eval/hn_0607_20261224`)을 확인하지 않았다.
- 로더 실측(이 PC, CPU): 새 config 의 지도 폴더(`projected_to_rgb_mc7nearL`, 링크 셋)로 val 2장 · train 1장을 읽어 RGB · event · radar 텐서가 표준 지도와 같고 LiDAR 텐서만 다르며 `projected_to_rgb_mc7near` 의 것과 같음을 확인했다. 값이 있는 LiDAR 화소 비율은 1024 입력에서 19.4% → 25.0%(val 0번), 14.7% → 20.2%(val 137번)다.
- 이 PC 의 `/mnt/SSD2/dset/MUSES/projected_to_rgb_mc7nearL/` 은 이 확인을 위해 만든 링크 폴더다(링크 셋, 자료 사본 없음).
