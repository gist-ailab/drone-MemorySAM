# DRN-261223-07 · 예전 7x7 지도 학습의 LiDAR 의존도 재평가 — 작업 기록

## 2026-12-23 ~ 24 등록과 준비 (세션 "mmsam | manuscript discussion", method)

- 예전 학습 세 항목과 config 가 같아 `lab-plan add` 가 거부했다. 학습 반복이 아니라 그 체크포인트의 평가이고 user 가 이 재평가의 등록을 직접 승인했으므로, 승인 문구를 사유로 남기고 `--force` 로 등록했다.
- 체크포인트 셋을 NAS 원본에서 복사해 md5 를 적었다(plan.md 2절). 지금 코드에서 빠지거나 남는 가중치 없이 열린다(P47-1 · seed2 는 strict 비교, seed3 는 strict 로드).
- CPU 확인(val 한 장, 384): P47-1 전 센서 0.911 · LiDAR 제거 0.918, seed3 전 센서 0.930 · LiDAR 제거 0.927(화소 정확도). 정상 예측이 나온다는 확인일 뿐이고 한 장이라 비교에 쓰지 않는다.
  - 첫 확인에서는 세 경우 모두 0.2198 이 나왔다. CPU 에서 쿼리 머리가 NaN 을 내는 기존 문제(ISSUE-044)였고, 어텐션을 기본 계산 방식으로 바꾸면 사라진다. GPU 평가에는 해당하지 않는다.
- 평가 스크립트 `scripts/runs/eval_muses_old_lidar_dependence.sh`: 명령 18개가 맞게 만들어지는 것을 `DRY=1` 로 확인했다. GPU 에서 돌려 보지는 않았다.
- 체크포인트와 필요한 지도: 이 PC 의 `/mnt/SSD2/muses_lidar_input_20261223/`(`ckpts/`, `maps_dgf_val_event_radar.tar`, LiDAR 는 `maps_lidar3_trainval.tar` 의 `projected_to_rgb_dgf/lidar/val`). 체크포인트는 `/ailab_mat2/personal/jemo_maeng/dset/MUSES_lidar_input_20261223/ckpts/` 에도 md5 를 맞춰 두었다(게이트웨이가 돌아와야 읽힌다).
