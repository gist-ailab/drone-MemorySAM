# DRN-261223-06 · MUSES LiDAR 입력 지도 비교 — 작업 기록

## 2026-12-23 ~ 24 등록과 준비 (세션 "mmsam | manuscript discussion", method)

- 중복 확인: `lab-plan check` "LiDAR 단독" · "밀도화" · "P47-1" · "가까운 점" · "입력 표현" · "misregist". 겹치는 것은 앞 단계 DRN-261222-02(축소 규칙과 전용 인코더, 지도는 고정)와 예전 4센서 학습 P47-1(세 가지를 함께 바꿈)이다. 지도 하나씩 바꾼 LiDAR 단독 비교는 없다.
- 지도 생성 코드: 워커(glmcode)가 `tools/project_muses_dgfusion.py` 에 세트 `mc2` · `mc7near` 와 `splat_nearest()` 를 더하고 `tools/smoke_project_muses_lidar.py` 를 만들었다. 이 세션이 검수했다.
  - 고친 것: 확인 스크립트의 "mc2 는 지금 지도와 달라야 한다" 검사가 초기값 때문에 실패할 수 없는 구조였다.
  - 틀린 지도를 일부러 넣어(보정을 안 켠 mc2, 가까운 점 대신 최댓값, 세기 채널만 한 줄 어긋남) 검사가 실제로 실패하는 것을 확인했다.
- 지도: 로컬 MUSES 전체 2,500장(train 1,500 · val 250 · test 750)씩 두 벌을 만들었다. 실패 0.
- 만든 PNG 검산:
  - 점을 먼 것부터 하나씩 칠하는 느린 방법과 val 4장에서 비교해 다른 화소 0(최대 차이 0.0067 = 저장 단위 1/150).
  - 앞선 측정과 같은 val 32장, 작은 물체 224개 안의 배경 값 비율: 지금 18.9% · ① 15.5% · ② 22.3% · ③ 9.6%(앞선 측정 18.8 · 15.3 · 22.1 · 9.6%).
  - 기존 지도는 바이트 단위로 그대로다(`projected_to_rgb` · `projected_to_rgb_dgf` 와 다시 계산한 값이 일치).
- 학습 변환(실제 train 3장, L1 과 같은 난수)과 평가 변환(val 3장, 1536): 라벨은 같고 LiDAR 만 다르다. 평가 입력에서 값이 있는 화소는 L1 9.8 ~ 11.9%, ① 9.9 ~ 12.2%, ② · ③ 17.6 ~ 22.3% 다. GPU 에서 모델과 함께 돌려 보지는 않았다.
- 나눠 줄 파일: 이 PC 의 `/mnt/SSD2/muses_lidar_input_20261223/`(지도 묶음 둘, 체크포인트 셋, `README.md`, `md5.txt`). 풀린 원본은 `/mnt/SSD2/dset/MUSES/projected_to_rgb_mc2` · `projected_to_rgb_mc7near` · `projected_to_rgb_dgf` 다. 연구실 공유 저장소에도 두려 했으나 12-24 01:15 에 게이트웨이(210.125.85.207)가 끊겨 있어 체크포인트만 올라가 있다.
- 12-24 01:15 상태: yeon · levine · bengio · lecun 접속 불가, drone-demo · amphibious-demo 만 가능. 두 서버의 빈 디스크는 37GB · 35GB 다. 다른 서버용 config 는 labq 가 `DATASET.ROOT` · `TEST.FILE` · `SAVE_DIR` 만 바꿔 만든다(새 config 로 확인함).

## 2026-12-24 04:36 기동 (method 요청, manager 기동)

- 요청: manager 수신함 `20261224-043110-request-55194c1c`. 승인 = user 가 2026-12-23 14:37 에 이 세션에서 직접 "응 그렇게 해".
- DRN-261223-07(예전 모델 재평가)과 한 체인으로 hinton GPU0 에서 돈다. 07 이 끝나면 ① 움직임 보정 2x2 → ③ 7x7 가까운 점 우선 → ② 7x7 최댓값 순서로 학습하고, 끝날 때마다 공식 val 1536 · 1024 를 잰다.
- 지도 묶음은 hinton 의 기존 파일을 덮지 않게 풀었고, 세 지도의 LiDAR 파일이 train + val 1,750장씩이다(manager 확인). hinton 용 config 세 개는 manager 가 파생해 올렸다(develop a0a6482).
- 지도가 없는 서버로 가지 않도록 labq 대기열에는 넣지 않았다. 연구실 서버가 돌아오면 남은 팔을 그쪽으로 옮긴다.
- 비교 대상 L1 은 bengio(RTX 3090)에서 학습했다. 이 세 팔은 hinton(TITAN RTX)에서 학습하므로 서버가 다르다. 세 팔끼리의 비교는 같은 서버다.
