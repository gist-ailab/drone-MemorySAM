# DRN-261223-07 · 예전 7x7 지도 학습의 LiDAR 의존도 재평가 — 작업 기록

## 2026-12-23 ~ 24 등록과 준비 (세션 "mmsam | manuscript discussion", method)

- 예전 학습 세 항목과 config 가 같아 `lab-plan add` 가 거부했다. 학습 반복이 아니라 그 체크포인트의 평가이고 user 가 이 재평가의 등록을 직접 승인했으므로, 승인 문구를 사유로 남기고 `--force` 로 등록했다.
- 체크포인트 셋을 NAS 원본에서 복사해 md5 를 적었다(plan.md 2절). 지금 코드에서 빠지거나 남는 가중치 없이 열린다(P47-1 · seed2 는 strict 비교, seed3 는 strict 로드).
- CPU 확인(val 한 장, 384): P47-1 전 센서 0.911 · LiDAR 제거 0.918, seed3 전 센서 0.930 · LiDAR 제거 0.927(화소 정확도). 정상 예측이 나온다는 확인일 뿐이고 한 장이라 비교에 쓰지 않는다.
  - 첫 확인에서는 세 경우 모두 0.2198 이 나왔다. CPU 에서 쿼리 머리가 NaN 을 내는 기존 문제(ISSUE-044)였고, 어텐션을 기본 계산 방식으로 바꾸면 사라진다. GPU 평가에는 해당하지 않는다.
- 평가 스크립트 `scripts/runs/eval_muses_old_lidar_dependence.sh`: 명령 18개가 맞게 만들어지는 것을 `DRY=1` 로 확인했다. GPU 에서 돌려 보지는 않았다.
- 체크포인트와 필요한 지도: 이 PC 의 `/mnt/SSD2/muses_lidar_input_20261223/`(`ckpts/`, `maps_dgf_val_event_radar.tar`, LiDAR 는 `maps_lidar3_trainval.tar` 의 `projected_to_rgb_dgf/lidar/val`). 체크포인트는 `/ailab_mat2/personal/jemo_maeng/dset/MUSES_lidar_input_20261223/ckpts/` 에도 md5 를 맞춰 두었다(게이트웨이가 돌아와야 읽힌다).

## 2026-12-24 04:36 기동 (method 요청, manager 기동)

- 요청: manager 수신함 `20261224-043107-request-1bdc8029`. 승인 = user 가 2026-12-23 14:37 에 이 세션에서 직접 "응 그렇게 해".
- hinton GPU0(TITAN RTX), tmux `labq:hn0607`, 로그 `/SSDc/jemo_maeng/labq/eval/hn_0607_20261224/chain.log`. 체크포인트 셋과 지도 묶음의 md5 가 모두 일치했다(manager 확인).
- 세 체크포인트의 1024 · 전 센서 칸을 먼저 재서 82.58 · 82.35 · 82.05 와 ±0.1 안에서 맞는지 본다. 하나라도 벗어나면 자동으로 멈춘다. 한 칸이 약 9분(장당 2.2초)이다.

## 2026-12-24 04:46 ~ 04:57 첫 칸 통과, 평가는 다른 GPU 로 미룸

- 첫 칸(P47-1 = 7x7 최댓값 지도 + 움직임 보정으로 학습한 4센서 모델, 1024 · 전 센서 · val 250장): 하네스 내부 1024 값 82.659, 기대 82.58 과 ±0.1 안에서 맞는다(통과). 공식 채점은 82.43 이다.
- 체인의 재현 검사가 없는 키(`mIoU`)를 읽어 이 정상 결과를 실패로 처리했다. 올바른 키는 `internal_letterbox_1024` 안의 `mIoU_present_classes` 다. 이 세션이 결과 파일의 구조를 보고 manager 에게 알렸고, manager 가 고친 체인(`hn_0607_v2.sh`)에서 같은 칸이 통과했다.
- 그 사이 옛 체인이 DRN-261223-06 의 첫 학습을 04:46:42 에 시작해 GPU0 에서 평가와 겹쳤다. manager 가 04:57:18 에 평가를 멈추고 학습을 남겼다. 이 항목의 나머지 17칸은 다른 GPU 가 비면 돌린다. 끝난 칸은 폴더에 결과가 있어 다시 돌리지 않는다.
- 결과 폴더: hinton `/SSDc/jemo_maeng/labq/eval/hn_0607_20261224/muses_old_lidar_dependence_20261224/`.

## 2026-12-24 08:29 ~ 10:05 drone-demo 에서 18칸 완료

- RTX 5090 한 장에서 약 1시간 36분. 18칸 모두 rc=0. 원본은 NAS `analysis_logs/muses_old_lidar_dependence_20261224/` 에 있고 이 세션이 report.json 18개를 다시 읽어 manager 보고값과 일치함을 확인했다.
- 유효 조건: 기준 s3 의 내부 1024 값이 82.160 으로 기대 82.05 보다 0.11 높아 ±0.1 을 0.01 넘었다. 다른 두 모델은 통과했다. s3 를 빼도 결론이 같아 그대로 분석했다(`analysis.md` 2절).
