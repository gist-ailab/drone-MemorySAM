판정은 이 파일이 아니라 `lab-plan verdict DRN-261227-02 --analysis .claude_logs/tasks/DRN-261227-02/analysis.md`로 기록한다.

# DRN-261227-02 · MUSES 4센서에서 LiDAR 지도의 요소 분해 (mc7max · mc2 두 팔) — 계획

- 등록: 2026-12-27 23:25, 세션 "mmsam | manuscript discussion"(method). 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261227-02`.
- 승인: user 직접(이 세션, 2026-12-27) "응 강제 등록하고 기동 요청해줘". 물은 내용 = 요소 분해 두 팔을 `lab-plan add --force` 로 등록하고 monitoring 세션에 배치를 요청해도 되는가. 등록 도구가 DRN-261226-01 과의 중복(근거 = 태그)으로 거부해 강제 등록이 필요했다.

## 1. 무엇을 보는가

LiDAR 지도를 mc7near(움직임 보정 + 점 7x7 + 가까운 점 우선)로 바꾼 4센서 단일 패스가 세 시드 82.87 · 82.83 · 82.85 로 올랐다(기준 82.06 · 81.99, DRN-261226-01). 세 요소 가운데 무엇이 4센서 이득을 만드는지를 가른다. 2026-08 에 val 이 오르고 공식 test 가 내렸던 시도(P47-MUB D-1)의 LiDAR 지도가 점 7x7 최댓값이었으므로, 그 지도를 지금 레시피에 LiDAR 만 바꿔 넣은 결과는 test 제출의 위험을 가늠하는 데에도 쓰인다.

## 2. 팔 (같은 시드 20260902, mc7near 팔의 config 와 `DATASET.PROJ_DIR` · `SAVE_DIR` 만 다름)

| 팔 | LiDAR 지도 | 움직임 보정 | 점 크기 | 겹칠 때 | config | 지도 폴더(링크) |
|---|---|---|---|---|---|---|
| (끝남) 표준 지도, DRN-261224-02 | `projected_to_rgb` | 끔 | 2x2 | 최댓값 | `…A2L9singlepassSRlidar_s2_768.yaml` | |
| **mc2** | `projected_to_rgb_mc2` | 켬 | 2x2 | 최댓값 | `…A2L9singlepassSRlidar_mc2_s2_768.yaml` | `projected_to_rgb_mc2L` |
| **mc7max** | `projected_to_rgb_dgf` | 켬 | 7x7 | 최댓값 | `…A2L9singlepassSRlidar_mc7max_s2_768.yaml` | `projected_to_rgb_mc7maxL` |
| (끝남) mc7near, DRN-261226-01 | `projected_to_rgb_mc7near` | 켬 | 7x7 | 가까운 점 우선 | `…A2L9singlepassSRlidar_mc7near_s2_768.yaml` | `projected_to_rgb_mc7nearL` |

- 지도 폴더는 서버의 MUSES 폴더 아래에 링크 셋으로 만든다: `lidar` → 위 표의 LiDAR 지도 폴더의 `lidar`, `event_camera` · `radar` → `../projected_to_rgb/` 의 것. 로더는 고치지 않는다.
- 허브에서 두 config 로 로더를 실제로 돌려 RGB · event · radar 는 표준 지도와 같고 LiDAR 만 해당 지도로 읽히는 것을 확인했다(val 2장 · train 1장).
- 순서: mc7max 를 먼저 돈다(test 위험과 관련된 쪽).

## 3. 기준 (정본은 lab-plan)

- 주 지표: 공식 val 250장 정사각 1536, 학습기 val-best.
- 읽는 법: 두 팔 사이의 차이가 0.30 이상이면 그 요소의 효과로 읽고, 0.30 미만이면 시드 하나로는 구별하지 않는다.
  - 움직임 보정 = mc2 − 81.94
  - 점 크기 = mc7max − mc2
  - 겹칠 때의 규칙 = 82.87 − mc7max
- H1(이득의 대부분은 점 7x7): mc2 가 82.36 이상이거나 mc7max 가 82.36 미만이면 기각.
- H2(겹칠 때의 규칙이 4센서에서도 차이를 만든다): 82.87 − mc7max 가 +0.30 미만이면 기각.
- 보조: 채움 없음 1536, LiDAR 제거 칸과 LiDAR 의 몫, LiDAR 만, RGB 만.
- 사전 예측(결과 전, 확신 낮음): mc2 82.0 ~ 82.4, mc7max 82.3 ~ 82.8.

## 4. 한계

- 팔마다 시드 하나다. mc7near 팔의 세 시드는 82.83 ~ 82.87 로 좁았지만 다른 팔의 편차는 모른다.
- LiDAR 단독 비교에서 mc7max 팔의 학습이 중간에 무너졌다(DRN-261223-06). 4센서 학습에서도 무너지면 그 팔은 비교에 쓰지 않고 그 사실을 적는다(학습기 val 이 5 epoch 사이에 10 이상 떨어지고 끝까지 회복하지 못하면 무너진 것으로 본다).
- 공식 val 만 본다.
