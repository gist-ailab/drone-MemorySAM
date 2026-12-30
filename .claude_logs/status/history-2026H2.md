---
split_from: 01_project_status.md
created: 2026-07-08
period: 2026-07-01 ~ 2026-12-31
---

> **역할**: 2026 하반기(2026-07-01~) 역시간순 진행 로그. **새 진행 엔트리는 이 파일 최상단(이 안내 블록 바로 아래)에 추가**한다.
> 현재 상태는 [current.md](current.md), 2026-06-30 이전 이력은 [history-2026H1.md](history-2026H1.md) 참조.

## 2026-12-30 낮 — 모델 안 층의 첫 시드: 두 길 모두 82.78 · ViT 흐름에만 82.68, 두 선 통과 (세션 "mmsam | manuscript discussion", method)

- 입력: 움직임 보정만 한 LiDAR 지도. 같은 지도 · 같은 시드의 기준은 82.11(LiDAR 의 몫 +0.77), 손으로 만든 지도는 82.87(+1.56). 모두 RTX 5090 학습, 공식 val 정사각 1536.
- 층의 출력을 두 길 모두에 넣은 팔 82.78(LiDAR 의 몫 +1.50, 채움 없음 82.77), ViT 흐름에만 넣은 팔 82.68(+1.28, 82.43). H1(82.36 이상) · H2(+1.2 이상) 성립. 두 팔의 차이 0.10 은 구별 폭 미만이라 넣는 자리는 ViT 흐름만으로 충분하다고 읽는다.
- 학습된 β 는 280 · 299 로 초기값 300 근처에 머물렀다. 보인 것은 "손 규칙을 모델 안의 층으로 옮겨도 같은 이득"까지다.
- GPU 종류가 어긋나(첫 팔 hinton RTX 3090, 둘째 팔 drone-demo RTX 5090) 첫 팔을 RTX 5090 에서 한 번 더 돌렸고, 판정은 RTX 5090 값으로 하기로 결과 전에 적었다(plan.md 9절).
- 둘째 시드 한 쌍(층 팔 · 같은 지도의 기준)을 14:25 에 넣었다. 유지 기준은 같은 시드의 기준 대비 +0.30 이상.
- user(12-30 새벽): 비 RGB 센서에 공통으로 쓸 수 있는 구조안을 요청(지금 실험은 그대로). 입력 층을 희소 센서 공통으로 넓히는 초안을 설명했다(plan.md 8절). event 로 넓힌 팔은 user 답 대기. event · radar 는 클래스별로도 일관된 기여가 없어 가능성을 낮게 본다.
- user 가 monitoring 세션에서 DRN-261226-01(새 LiDAR 지도)을 직접 채택했고 test 제출용 zip 이 준비됐다.

## 2026-12-30 새벽 — 모델 안 층의 학습 전 확인: 표준 지도 82.48(미달) → 움직임 보정 지도 82.87(통과), 두 팔 투입 (세션 "mmsam | manuscript discussion", method)

- 첫 확인(12-29 02시, manager): 손으로 만든 지도로 학습한 체크포인트에 표준 지도 + 고정 연산을 넣으면 82.48(연산 없음 81.86, 손으로 만든 지도 82.87). 선 82.57 에 0.09 못 미쳐 학습을 넣지 않았다.
- 이 세션이 12-29 01:15 ~ 12-30 00:10 사이 끊겨 있어 결과를 하루 늦게 읽었다.
- 원인 확인(CPU, val 영상 4장): 손으로 만든 지도와의 유효 영역 IoU 가 표준 지도 + 연산 0.881, 움직임 보정 지도 + 연산 0.977. 첫 확인이 움직임 보정의 유무와 연산을 한꺼번에 쟀다(설계 실수).
- 재확인(1회 한정, 재기 전에 plan.md 7절에 기록): 움직임 보정 지도 + 고정 연산 82.87 로 손으로 만든 지도와 같다. 선을 넘어 두 팔을 넣는다.
- 두 팔의 입력 지도를 결과 전에 움직임 보정 지도로 바꿨다(lab-plan edit). 같은 지도 · 같은 시드의 기준은 82.11(DRN-261227-02). 표준 지도 팔은 넣지 않았고 user 결정으로 남겼다.
- analysis 세션의 DRN-261229-01(얕은 블록 토큰을 융합 입력에 더함)이 develop 에 합쳐졌다. 내 스모크는 병합 뒤에도 ALL PASS.

## 2026-12-29 새벽 — 모델 쪽 첫 두 건: LiDAR 의 몫이 들어오는 길 측정, 가까운 점 우선 모으기를 모델 안의 층으로 (세션 "mmsam | manuscript discussion", method)

- LiDAR 의 몫이 들어오는 길(DRN-261228-01, 학습 없음, 평가 8회): 고해상 경로에서 LiDAR 를 빼면 새 지도 모델 82.87 → 82.47, 기준 82.06 → 81.85. 대조(event · radar) 보정 뒤 고해상 경로의 몫은 0.37(전체 1.56 의 24%) · 0.13(전체 0.88, 대조와 구별하기 어려움). 주로 주 경로다. 닫음 제안.
- SPARSE_SPLAT(DRN-261228-02): 손 규칙 "겹칠 때 가까운 점을 남긴다"를 모델 안의 학습 층으로 옮겼다(β · 창 가중 · 점수 가지 67개 파라미터, 초기값 = 손 규칙). 구현은 labcode 워커, 검수는 method(스모크 15항목, 실제 지도에서 시제품과 출력 일치). develop 007b1bd3. 표준 지도에 이 연산을 적용한 지도는 손으로 만든 지도와 유효 영역 IoU 0.91, 거리 차 중앙값 0.17 m(train 영상 2장, 창 5).
- 팔 둘(시드 20260902, 표준 지도): 층의 출력을 두 길 모두에 · ViT 흐름에만. 선 82.36 이상 진행, 82.06 이하 기각. RTX 3090 두 장(bengio · lecun)에 배치 예정이고, 그 전에 확인 평가 2회(손으로 만든 지도로 학습한 체크포인트 + 표준 지도 ± 고정 연산)를 돈다.
- 이 설계는 user 에게 물었으나(12-28 21시) 답을 받기 전이다. user 가 직접 말한 방향 안에서 method 권한으로 등록했다. 다른 세션이 전한 user 지시(빈 lecun 에 새 방법을 넣어 달라)는 승인으로 쓰지 않았다.
- 이 세션이 12-28 21:48 ~ 12-29 01:10 사이 멈춰 있어 manager 가 잡아 둔 자리의 기한(01:00)을 넘겼다. 01:11 에 커밋과 config 를 보냈다.
- analysis 세션은 겹치지 않는 팔(희소 센서의 블록 6 · 12 토큰을 마지막 블록 토큰에 저랭크 잔차로 더해 융합 입력을 만듦)을 준비 중이다. injector 는 양쪽 모두 하지 않았다.

## 2026-12-28 저녁 — 새 LiDAR 지도 3시드 +0.85, 지도 요소 분해(가까운 점 우선만 효과), user 의 방향 지적 (세션 "mmsam | manuscript discussion", method)

- 셋째 시드 한 쌍(DRN-261227-01): 새 지도 82.87 · 82.83 · 82.85, 기준 82.06 · 81.99 · 81.97(공식 val 정사각 1536). 3시드 평균의 차이 +0.85, 채움 없음 +0.54. 채택 제안 유지(tasks/DRN-261227-01/analysis.md).
- 지도 요소 분해(DRN-261227-02, user 동의로 강제 등록, 1시드): 움직임 보정만 82.11, 점 7x7 최댓값 82.04. 움직임 보정 +0.17, 점 크기 −0.07, 겹칠 때 가까운 점 우선 +0.83. 4센서 이득은 작고 얇은 9클래스(+1.4)에 몰려 있다. 닫음 제안(tasks/DRN-261227-02/analysis.md).
- **user 지적(12-28 저녁)**: 지금 필요한 것은 LiDAR 점수를 올리는 요령이 아니라 모델적으로 특징을 어떻게 넣어야 점수가 오르는가이고, 배치가 다른 방향으로 가고 있다. 12-27 ~ 28 의 학습 넷은 모두 입력 지도 쪽이었다. 지도 쪽 후속 학습은 더 넣지 않는다.
- 모델 쪽 제안을 user 에게 보고했다(답 대기): 가까운 점 우선을 patch embedding 앞의 학습 모듈로 옮기고, 그 출력을 넣는 자리(본 흐름 입력 · 전용 인코더 주입)를 비교한다.

## 2026-12-27 아침 — 새 LiDAR 지도 4센서 둘째 시드 82.83, 공식 val 기준 채택 제안 (세션 "mmsam | manuscript discussion", method)

- DRN-261226-01(LiDAR 지도만 움직임 보정 + 점 7x7 가까운 점 우선으로 바꾼 4센서 단일 패스) 둘째 시드(20260903): 공식 val 정사각 1536 82.83(같은 시드의 기준 81.99 대비 +0.84), 채움 없음 82.58(82.00), LiDAR 제거 81.11, LiDAR 의 몫 +1.72. 결과 전에 정한 유지 기준(82.29 이상 · 채움 없음 82.00 초과)을 넘었다.
- 두 시드 평균: 정사각 1536 82.85 대 82.02(+0.83), 채움 없음 82.67 대 82.13(+0.54), 정사각 1024 +0.50. 밤 네 칸 평균은 두 시드 모두 +1.7, 낮은 +0.65 · +0.42. LiDAR 를 뺀 점수는 기준과 같다.
- 판정 제안: 공식 val 기준 채택. user 확인 전이라 기록하지 않았다. test 는 재지 않았고, 제출 여부와 셋째 시드를 user 에게 묻는다.
- test 용 mc7near 지도(750장)는 허브에 있어 묶음을 만들어 두었다. 제출에 쓸 것을 고르는 규칙(val 로만: 시드 1 · 정사각 1536 · 학습기 val-best)을 manager 에게 전했다.

## 2026-12-27 새벽 — 전용 인코더 단독 학습 판독(닫음 제안), 새 LiDAR 지도 4센서 첫 시드 82.87 (세션 "mmsam | manuscript discussion", method)

- 전용 인코더 단독 학습(DRN-261225-01) 서버 측정을 판독했다. 사전학습 ConvNeXt 는 LiDAR 단독 47.75 · 46.89 까지 배우지만 4센서 예측에 더한 이득은 +0.00(비중 선택) · −0.31 / −0.41(비중 학습)이고, 지금 인코더도 +0.00 이다. 닫음 기준에 해당해 판정 제안은 닫음이다(user 확인 대기). 1단계의 유효 차원 기준(8 이상)은 두 팔 모두 못 넘었다(A 7.0 · 6.9, C 6.4 · 6.9).
- LiDAR 지도 비교(DRN-261223-06): 움직임 보정 58.55, 점 7x7 가까운 점 우선 65.34(공식 val 1536, LiDAR 단독). 점 7x7 최댓값 팔은 학습기 val 이 epoch 10 의 57.52 에서 epoch 15 에 17.57 로 무너져 비교에 쓰지 않는다. 판정 제안은 가까운 점 우선 채택이다.
- 새 LiDAR 지도를 넣은 4센서 단일 패스(DRN-261226-01) 첫 시드: 공식 val 정사각 1536 82.87(기준 82.06, 한 변수 비교 대상 81.94), 채움 없음 82.76, LiDAR 제거 81.31, LiDAR 만 60.37, LiDAR 의 몫 +1.56(비교 대상 +0.85), 밤 네 칸 평균 +1.73 · 낮 +0.65. 사전 기준의 "진행"이다. 이 세션의 사전 예측(82.0 ~ 82.5)보다 높았다.
- 둘째 시드(20260903)를 대기열에 넣었다. 기준 둘째 시드는 81.99(manager 보고)라 유지 기준은 82.29 다.
- user 의 물음(12-27 01:07): 전용 인코더로 LiDAR 과제가 어느 정도 되는데도 멀티모달에서 활용되지 않는가. 답: 옆에 붙이는 방식으로는 그렇고, 입력 지도를 고치면 4센서 모델의 LiDAR 몫이 커진다.

## 2026-12-26 새벽 — 따로 학습한 인코더의 첫 결과, 새 LiDAR 지도의 4센서 학습 등록 (세션 "mmsam | manuscript discussion", method)

- 전용 인코더 단독 학습(DRN-261225-01): 사전학습 ConvNeXt 는 LiDAR 만으로 47.75 까지 배웠다(첫 시드). 지금 인코더는 10.70 · 10.40(무작위 고정 대조 5.42). 무작위 초기화 ConvNeXt 는 학습률을 낮춰도 발산해 판정에서 뺀다.
- 첫 시드의 예측을 4센서 예측에 더한 예비 측정(이 세션 CPU): 지금 인코더 +0.00 · 사전학습 ConvNeXt +0.00(비중 선택), 학습하는 읽기로는 +0.01 · −0.31. LiDAR 단독 DINOv3 예측에 더하면 ConvNeXt 는 밤 +1.5 · 낮 −0.7 로 전체 −0.14 다. 판정은 서버의 두 시드 측정 뒤에 한다.
- LiDAR 지도 비교(DRN-261223-06) 셋째 팔: 점 7x7 가까운 점 우선이 LiDAR 단독 65.34(움직임 보정만 58.55, monitoring 보고). 이 지도를 4센서 단일 패스에 넣는 학습을 DRN-261226-01 로 등록했다. 예전 같은 방향 시도(P47-MUB D-1, val 상승 · test 하락으로 기각)와 다른 점과 기준은 tasks/DRN-261226-01/plan.md.
- user 지시(12-26 00:3x): 남은 TODO 는 판정에 쓰는 팔까지 넣어 내일까지 한다.

## 2026-12-25 저녁 — 전용 인코더 단독 진단 기동, 결합 측정 도구 보정, 이틀치 정리 페이지 (세션 "mmsam | manuscript discussion", method)

- DRN-261225-01(전용 인코더를 4센서 모델 없이 따로 학습해 확인) 기동: amphibious-demo, 학습 7개 가운데 팔 A(지금 인코더 단독 학습) 두 시드가 먼저 돈다. 20 epoch 에서 LiDAR 단독 val 9.4 ~ 9.5(끝나지 않은 값).
- 결합 측정의 참고값(`ref4`)이 유효 조건을 어겼다(정보 없는 대조 −1.81). 원인은 val 250장이 녹화 41개의 비슷한 장면이고 드문 클래스가 몇 장에 몰려 2층 분류기가 장면을 외우는 것이다. 화소 자료를 받아 읽기 방식을 보정했다: 녹화 단위 5겹, 다른 녹화의 출력을 대조로, 추가 모델은 클래스 logits 만, 읽기는 `wsel`(비중 선택, 학습 없음)과 `mix`(파라미터 2개). 도구 develop 96e6457, 사전 기준 수정은 `lab-plan` 이력과 tasks/DRN-261225-01/plan.md 정정 절.
- 같은 방식의 참고값: LiDAR 단독 DINOv3 의 예측을 4센서 예측에 더하면 +0.00(mix −0.33), 4센서 다른 시드는 +0.53(90% 구간 +0.29 ~ +0.82). 화소마다 맞는 쪽을 고르는 상한은 LiDAR +4.91 · 다른 시드 +3.01 이다.
- monitoring 세션의 센서 정보 측정을 받아 원본 수치를 확인했다: 입력의 세부는 토큰화에서 잃지 않고 블록 6 뒤에 줄며, 블록 24 토큰에 되돌려 붙여도 구분력이 오르지 않는다(tasks/DRN-261225-01/log.md 19:35 절).
- user 요청으로 12-24 ~ 25 실험을 그림과 함께 한 페이지로 정리했다(아티팩트, 비공개). LiDAR 단독 모델의 특징(전용 인코더 학습 전 · 후, 블록 6 · 24)과 4센서 대 LiDAR 단독 예측 비교 그림을 넣었다.
- 워커 산출물 검수에서 놓친 것 하나: smoke 도구의 임시 폴더가 이 세션의 경로로 고정되어 서버에서 실패했다(manager 가 발견, 수정함).
- 22시: 팔 A 가 끝났다(LiDAR 단독 val 10.70 · 10.40, 인코더를 무작위로 고정한 대조 5.42, manager 보고). 무작위 초기화 ConvNeXt 팔은 공통 설정에서 두 시드 모두 발산해, 최적화 설정만 바꾼 재학습 1회(학습률 1e-4, warmup 5 epoch, clip 1.0)를 등록하고 요청했다. 판정에서의 취급과 사전학습 팔과의 비교를 읽는 법은 tasks/DRN-261225-01/plan.md 정정 절 22:15.

## 2026-12-25 — 희소 센서 입력 수정 세 건의 결과, 전용 인코더 단독 학습 진단 설계 (세션 "mmsam | manuscript discussion", method)

- **4센서 모델에 희소 센서 수정을 넣은 세 실험**(공식 val 정사각 1536, 시드 s2, 기준 단일 패스 82.06): 세 센서에 값 보존 축소(DRN-261223-05) 81.77, LiDAR 에만 값 보존 축소(DRN-261224-02) 81.94, 센서별 전용 인코더(DRN-261224-03) 82.17. LiDAR 만 남긴 점수는 48.91 → 51.2 ~ 51.9 로 오르지만 LiDAR 의 몫(모두 − LiDAR 제거)은 0.88 → 0.76 ~ 0.85 로 그대로다. 03 의 인코더는 꺼도 점수가 같고(82.48 / 82.46) 출력의 유효 차원이 1.0 ~ 1.1 이다. 05 · 02 는 기각, 03 은 시드를 늘리지 않고 닫는 것을 제안했다.
- **DELIVER 단일 패스를 DGFusion 입력 처리로(DRN-261223-02)**: test 58.26(기준 59.56), val 68.50(69.76). 기각 제안. 그 위에 어댑터를 얹는 DRN-261223-03 · 04 는 user 가 12-24 에 미뤄 보류 표시를 했다.
- **DRN-261225-01 등록**(user 요청): 전용 희소 인코더를 4센서 모델에 붙이기 전에 LiDAR 만으로 따로 학습해 (1) 배우는지 (2) DINOv3 의 LiDAR 표현에 없는 정보인지 (3) 4센서 예측에 새 정보를 더하는지 확인한다. 팔은 지금 인코더 단독 학습 · 무작위 고정 대조 · ConvNeXt-T 무작위 초기화 · DINOv3 ConvNeXt-T 사전학습. (3)을 통과한 팔이 있을 때만 4센서 결합으로 간다.
- 착수 전 CPU 확인: LiDAR 지도의 한 칸(16화소)만 보면 토큰 구분력 7.5 ~ 7.9, 위치만 알아도 10.59, 432화소 창까지 넓히면 17.27. 지금 인코더(약 36화소)가 블록 6 토큰 21.14 에 못 미치는 것은 구조의 한계다.
- 근거: `tasks/DRN-261223-05 · 261224-02 · 261224-03 · 261223-02/analysis.md`, `tasks/DRN-261225-01/plan.md`.

## 2026-12-24 낮 — (다) 값 교환 SGA 완주, 예전 7x7 모델의 LiDAR 의존도 재평가 (세션 "mmsam | manuscript discussion", method)

- **(다) DRN-261223-01(DGFusion 학습 기하 + 값 교환 SGA)**: 정사각 1536 에서 80.24((가)보다 +0.47), 채움 없음 1536 에서 82.81(+0.23). 이득의 대부분이 bicycle · rider 에서 나오고 이 둘은 시드에 따라 2 ~ 3 움직인다. 보류를 제안했다. 근거: `tasks/DRN-261223-01/analysis.md`.
- **DRN-261223-07(예전 4센서 모델 셋에서 LiDAR 를 빼 보는 재평가, 학습 없음)**: 7x7 지도로 학습한 모델은 LiDAR 만 남긴 점수가 56.19 로 기준 두 시드 평균 45.02 보다 11.2 높다. 센서가 모두 있을 때 LiDAR 를 빼면 떨어지는 폭은 1.94 로 기준 2.88 보다 작다. 신호를 살리면 LiDAR 특징은 좋아지지만 융합이 LiDAR 를 더 쓰게 되지는 않았다. 근거: `tasks/DRN-261223-07/analysis.md`.
- 지금 기준 모델(단일 패스 s2)의 센서별 몫을 기존 결측 표에서 계산했다: LiDAR +0.88(낮 +0.50 · 밤 +2.83), event +0.07, radar +0.09.
- **ViT-B 어댑터 네 팔(DRN-261210-02 · 261214-01)** 의 분석 문서를 채웠다. S 가 단일 패스보다 val +1.73 · test +0.65(2시드) 높지만 ViT-L 에서 재현되지 않아 닫는 것을 제안했다.
- hinton 체인의 재현 검사 키 오류로 06 의 첫 학습이 07 보다 먼저 시작됐고, 07 은 drone-demo 에서 끝났다. DRN-261223-05(4센서 축소 보정)는 10:07 에 drone-demo 에서 시작했다.

## 2026-12-24 새벽 — 채움 없는 평가로 (가)의 하락 원인 확인, LiDAR 입력 비교 기동 (세션 "mmsam | manuscript discussion", method)

- DGFusion 학습 기하의 단일 패스(DRN-261222-03): 하락(82.06 → 79.77)은 평가 입력의 위아래 채움에서 왔다. 채움 없이 재면 82.58 대 기준 82.25(+0.32, 1시드). 판정 제안을 기각에서 보류로 바꿨다. 평가 방식을 바꿀지는 user 결정.
- 같은 기하의 공유 안내 구조 어댑터(DRN-261222-04): (가) 대비 정사각 +0.19 · 채움 없음 −0.08. 둘째 시드 없이 닫는 것을 제안.
- LiDAR 단독 세 팔(DRN-261222-02): 값을 지키는 축소 +3.05 로 통과, 전용 희소 인코더는 그 위에 +0.45 로 중단 기준. 인코더 방향을 닫는 것을 제안.
- 새 등록 두 건 기동(hinton GPU0): 예전 7x7 모델의 LiDAR 제거 평가(DRN-261223-07), LiDAR 입력 지도 비교 세 학습(DRN-261223-06).
- 고침: labq 가 콜론을 띄어 맞춘 config 를 기동하지 못하던 문제(3deed3a, manager 반영), 유효 라벨이 없는 조각에서 Loss 가 nan 으로 찍히던 표시 문제(f041ccc, 학습에는 영향 없음). 후자를 처음에 "가중치 손상"으로 잘못 알렸다가 정정했다.

## 2026-12-23 낮 — MUSES 결과 세 건 판독, 다음 단계 등록 (세션 "mmsam | manuscript discussion", method)
- MUSES 학습 기하를 DGFusion 과 맞춘 단일 패스(DRN-261222-03): 공식 val 1536 79.77(지금 기하 82.06, −2.29), 결측 15조합 61.73(64.67). 클래스 19개 중 18개 하락. 사전 기각 기준에 해당한다. 평가 배율을 DGFusion 과 같은 0.95배(1824)로 올리면 78.89 로 더 낮아, 평가 배율은 원인이 아니다. 남은 후보는 평가 입력의 채움(화면의 44%), 학습 길이, 조각이 덮는 범위이고, 채움은 재학습 없이 가를 수 있어 스크립트(`tools/diag_muses_rect_eval.py`)를 만들었다. 분석 `tasks/DRN-261222-03/analysis.md`.
- LiDAR 단독 진단(DRN-261222-02): 값이 있는 화소끼리만 평균하는 축소가 지금 축소보다 +3.05(53.52 → 56.56, 평가 1536), 1024 에서 +1.47. 사전 진행 기준 +2.0 충족. 전용 희소 인코더 판(L2)은 hinton 학습 중. 분석 `tasks/DRN-261222-02/analysis.md`.
- RGB 없이 학습한 전용 모델(DRN-261221-03): RGB 없는 7조합 평균 45.38 대 45.36(+0.02). RGB 를 빼고 학습해도 오르지 않는다. 분석 `tasks/DRN-261221-03/analysis.md`.
- 등록: MUSES 4센서 단일 패스에 같은 축소 수정을 적용한 런 DRN-261223-05(idea, user 확인 대기). config `amphibious-…_A2L9singlepassSR_s2_768.yaml`.

## 2026-12-23 — DELIVER 입력 처리를 DGFusion 과 맞춘 세 판, 평가 도구 수정 (세션 "mmsam | manuscript discussion", method)
- DGFusion 공식 저장소에서 DELIVER 학습 설정을 확인했다: MUSES 와 같은 학습 기하(짧은 변 512 ~ 2048 의 16단계 무작위, 조각 512×1024, 배치 8 · 200k 반복, 평가 1024²). 원본 1042² 대비 0.49 ~ 1.97배이고, 우리는 0.37 ~ 1.47배라 MUSES 보다 차이가 훨씬 작다. 카메라가 아닌 센서는 nearest 로 크기를 바꾸고, LiDAR · event 점은 3×3 으로 넓힌다(학습 · 평가 모두).
- user 지시("우리 deliver 를 dgfusion 에 맞게 맞춰줘", monitoring 이 직접 들음)로 두 옵션을 추가했다: `DATASET.SPARSE_RESAMPLE: nearest`, `DATASET.POINT_DILATION: {lidar: 3, event: 3}`(코딩 워커 glm, 이 세션 검수). 옵션이 없는 기존 config 의 학습 · 평가 입력은 이전 코드와 바이트 단위로 같다(108건 비교).
- 등록: DELIVER 단일 패스 DRN-261223-02(기하만 맞춘 판을 학습 시작 전에 정합 판으로 바꿈), 공유 안내 SGA DRN-261223-03, 값 교환 SGA DRN-261223-04. 맞춘 것 · 남긴 것 · 이유는 `tasks/DRN-261223-02/plan.md` 1절. 배치는 monitoring 이 한다.
- `tools/muses_robust_eval.py` 가 RGB 없는 모델에서 `KeyError: 'img'` 로 멈추던 것을 고쳤다(develop ae3a784).
- 소요 시간: DELIVER 단일 패스 ViT-L 40 epoch 은 RTX 5090 한 장 14시간 53분, RTX 3090 한 장 약 31시간이다.

## 2026-12-22 오후 — 목표 1순위 재정의와 희소 센서 입력 진단 설계 (세션 "mmsam | manuscript discussion", method)
- 세미나 질의응답 세션이 user 의 직접 발언 두 가지를 전했다: 목표 1순위는 센서가 모두 있을 때의 SOTA(EMM · RMM 2순위, RGB 없는 조합은 주 목표 아님), 그리고 "single pass 보다 성능이 높게하려면, 멀티모달을 잘 활용하려면 어떤 구조를 만들어야될지"에 대한 조사 · 설계 동의. 여지 확인 DRN-261221-03 은 user 가 그 세션에 직접 승인해 DELIVER 공개 벤치 키트 앞으로 옮겨졌다(이 세션은 drone-demo 판 config 024dc39 를 파생).
- GPU 전 측정(모델 없음, MUSES val 24장): 학습 · 평가의 bilinear(antialias) 축소가 LiDAR 거리 값을 같은 자리 유효 점 평균의 중앙값 0.26배(768) · 0.42배(1536)로 희석한다(±10% 안 0% · 12%). 유효 화소 정규화 축소는 1.000배 · 99.5% 이상을 지킨다. 동결 patch embedding 입력의 평균 절댓값은 LiDAR 0.012 · event 0.007 · radar 0.09 대 RGB 1.18. 원자료 NAS `analysis_logs/muses_sparse_input_resample_20261222/`.
- 등록: 문제 PRB-DRN-261222-01, 항목 DRN-261222-02(LiDAR 단독 세 팔: 지금 입력 · 유효 화소 정규화 축소 · 전용 희소 인코더를 동결 DINOv3 블록 6 · 12 · 18 에 주입, idea). 설계 `tasks/DRN-261222-02/plan.md`. 구현 · 기동은 user 확인 뒤.
- 신뢰도 감독 교환 팔 A(DRN-261221-01) 최종 평가 수신: 공식 val 81.55, 결측 15조합 64.42, RGB 없는 7조합 45.21 → 판정 제안 기각(`tasks/DRN-261221-01/analysis.md`, user 확인 대기).
- 센서별 안내 판(DRN-261216-02) 공식 test(user 제출, 붙여 넣은 결과, zip 은 추정): 79.932 = 단일 패스 80.201 대비 −0.27, 값 교환 80.216 대비 −0.28, DGFusion 79.5 대비 +0.43. pole 이 test −2.79 · val −3.46 로 두 분할에서 같이 빠진다(값 교환 판은 −0.16). 원본 NAS `submission_muses/muses_sgaPerCL_s2_1536_20261216/`, 표 `tasks/DRN-261216-02/analysis.md`.
- user 직접 동의("응 구현 맡기고 기동 요청해줘")로 DRN-261222-02 를 구현(코딩 워커 gpt1, llm-route 가 RuntimeError 로 끝나 patch 회수, 이 세션 검수 · 가드 두 곳 추가)해 develop 9bdfe9a 에 올리고 queued 로 바꿨다. 검증: 새 스모크 12항목 · smoke_sga ALL PASS, 가드 OK, 기존 13종 state_dict 해시 불변, 실제 MUSES 에서 L1 거리 보존 중앙값 1.000, ViT-L LiDAR 단독 L0 · L2 학습 1 step 손실 유한. 기동 요청을 manager 에 보냈다(`20261222-160433-launch_request-748cb1d6`).
- 세미나 질의응답 세션이 전한 요청(MUSES 를 DGFusion 과 같은 학습 기하로)으로 DRN-261222-03 (가) 단일 패스 · DRN-261222-04 (나) 공유 안내 SGA 를 등록하고 구현했다(native_crop: 정사각 채움을 되돌린 원본에서 짧은 변 512 ~ 2048 · 512×1024 조각, develop d0093d0). 실측: 지금 학습 조각의 라벨 255 비율 47.7% → 20.7%. user 직접 동의("응 amphibious 에서 단일 패스부터 기동 요청해줘")로 기동 요청(`20261222-172343-launch_request-20f0b9fc`). 같은 시간에 여지 확인 런의 7조합 결측 평가가 되도록 `tools/muses_robust_eval.py` 를 센서 셋에 맞췄다(e9a5788).

## 2026-12-22 — 구조 안내 어댑터(SGA): 팔 A 기동 확인, 값 교환 판의 출처 무게 통계 (세션 "mmsam | manuscript discussion", method)
- 팔 A(DRN-261221-01, 신뢰도 감독 교환)가 12-22 00:37 에 drone-demo 에서 기동됐다(manager 체인). 이 구현의 첫 GPU 실행이다. 기동 확인값이 CPU 확인값과 같고(`params=2,087,100`, `total_trainable=76,049,945`), epoch 5 까지 오류 없이 돌았다: 신뢰도 손실 0.0555 → 0.0230, 2.1 it/s, epoch 당 약 11분 22초, GPU 26.0GB. 학습 종료는 08시 무렵으로 추정한다.
- drone-demo 디스크는 user 가 monitoring 세션에서 직접 확인한 뒤 정리돼 여유가 71G 가 됐다(manager 보고).
- 값 교환 판(DRN-261217-01)의 출처 무게 통계(analysis, `tasks/DRN-261217-01/analysis_route.md`): 교환 경로도 고정 배선으로 수렴했다. 비 RGB 세 흐름은 RGB 에서, RGB 흐름은 LiDAR 에서 빌리고, RGB 를 0 으로 채워도 그 무게가 내려가지 않는다(lidar ← RGB 1.000 → 1.000). 화소 무작위 지움 15조합 평균(manager, 평가 1536)도 단일 패스보다 −0.30 ~ −0.38 이다. 제안서 1절에 추가 근거로 적었다.
- `tools/sga_rel_stats.py` 를 로컬 MUSES 로 미리 돌려 확인하고, 학습된 혼합 스칼라와 로짓 포화 비율을 출력에 더했다(코딩 워커 작성, 이 세션 검수).
- 팔 A 중간 점검(04시 30분 ~ 05시 30분, user 가 결과를 물음): epoch 19 체크포인트를 로컬 CPU 로 재니 0 으로 채운 센서의 신뢰도가 정상의 RGB 0.91 · radar 0.77 · LiDAR 0.64 · event 0.60배였다(기준 0.5 이하). 원인 두 가지를 실제 데이터로 확인했다: 특징 거리 정답이 빠진 센서에서 낮지 않다(희소 센서 0.33 ~ 0.91), RGB 머리는 손상을 볼 입력이 없다. 구현 전 정답 확인을 무작위 가중치로만 한 검증 누락이다(`tasks/DRN-261221-01/log.md`).
- 수정판 설계 · 구현 · GPU 전 확인: 정답 혼합(`REL_TARGET: hybrid`: 통째 결측 0, 구조적 손상은 입력이 바뀐 비율, 광학 손상은 특징 거리)과 원본 통계 가지(`REL_INPUT: raw`). 실제 MUSES 이미지로 머리만 600 step 학습시켜 0 으로 채운 센서의 신뢰도 ÷ 정상 값 0.010 ~ 0.071 을 확인했다. 첫 수정안(원본 통계를 기존 입력에 붙임)은 0.99 로 효과가 없어 버렸다. 제안서 9절.
- 등록: 팔 A 수정판 = DRN-261222-01(idea). 팔 B(DRN-261221-02)는 실행 전이라 설계를 수정판으로 고쳤다(`lab-plan edit`, 새 항목은 중복 검사에 걸림). 기동은 user 확인 뒤. monitoring 세션이 체인에서 옛 팔 B 를 뺐다.
- 팔 A 는 user 답이 없어 끝까지 돌았고(학습 종료 09시 무렵) 11시 37분 현재 평가 묶음(결측 15조합)이 돌고 있다.
- 오후, user 지적 두 번("네트워크가 알아내야 하는 걸 계산해서 넘겨준 것 아닌가", "목표는 결측 검출이 아니라 모달리티별 가중을 동적으로 바꾸게 하는 것")으로 수정판(DRN-261222-01, DRN-261221-02)의 기동 요청을 하지 않고 보류했다. 대안으로 낸 "센서별 보조 예측의 확신도에 고정"은 측정으로 기각(밤 ÷ 낮 0.98 ~ 1.00, 지운 센서 0.82 ~ 1.11배). 9월의 P55 기록을 다시 읽어, 움직인 유일한 사례의 조건(게이트 입력 = 각 센서 자신의 백본 특징 + 센서 간 일치도, 학습 = 분할 손실만)과 그때의 결론(달라지지만 점수는 그대로)을 `tasks/DRN-261222-01/log.md` 에 정리했다. 방향 결정은 user 답 대기.
- 14시대, "가중을 동적으로 하려면"에 답하기 위해 기준 모델(단일 패스 s2)의 융합 단계 가중을 직접 쟀다(MUSES val 32장, CPU, 입력 512). 교차 attention 이 RGB 에 주는 몫은 낮 0.595 → 밤 0.485 → 안개 낀 밤 0.378, RGB 를 0 으로 채우면 0.565 → 0.045. 클래스별 라우터의 RGB 무게는 0.500 → 0.376 → 0.271, 0 채움 0.496 → 0.007(LiDAR 무게는 0.152 → 0.254 → 0.332). 교환이 들어간 팔 A epoch 19 에서도 두 가중은 움직인다. 이 둘은 각 센서 자신의 토큰 · 특징에서 계산되고, 굳은 SGA 세기 게이트 · 교환 출처 무게는 곁가지의 공유 특징에서 계산된다. 원자료 NAS `analysis_logs/muses_singlepass_s2_fusion_dyn_20261222/`, 상세 `tasks/DRN-261222-01/log.md`. CPU 에서 m2f 머리 출력이 NaN 인 것을 발견해 ISSUE-044 로 등록.
- 팔 A(DRN-261221-01) 학습 완료(08:44), 공식 val 1536 = 81.55(센서별 안내 81.75, 단일 패스 82.06). 결측 표와 기제 측정은 평가 중(manager 보고).
- 발표 자료 v21(발표 자료 세션, 22 ~ 24번 슬라이드)에 대해 user 가 물어 확인: 값 교환 판의 구조 · 결과 · 분석이고 팔 A 는 예정 실험으로만 적혀 있다. 24번 첫 불릿("Value exchange 는 센서가 빠졌을 때 작동")은 출처 무게 통계와 맞지 않아 수정안을 제시했다(v22 요청 여부는 user 답 대기).

## 2026-12-21 — 구조 안내 어댑터(SGA): 값 교환 · 세기 게이트 결과를 받아 "신뢰도 감독 교환" 제안 · 구현 (세션 "mmsam | manuscript discussion", method)
- 받은 결과(manager · analysis 측정, 평가 1536): 값 교환 판(DRN-261217-01) 공식 val 82.05 · 결측 15조합 64.92 · RGB 없는 7조합 45.82, 세기 게이트 판(DRN-261217-02) 81.81 · 64.87 · 45.87. 둘 다 사전 기각 기준(결측 15조합 ≤ 65.00)에 해당한다. 판정 제안 = 기각, user 확인 대기.
- 세기 게이트의 게이트는 센서를 0 으로 채워도 반응하지 않았고(RGB 지점 3: 3.73 → 3.74), 꺼도 RGB 가 빠진 입력의 점수가 그대로였다(끄면 낮 0.05 / 밤 0.02 하락). 값 교환은 RGB 가 빠진 입력에서 끄면 낮 0.81 / 밤 3.89 하락했으나 판 사이의 결측 평균은 같았다. 값 교환은 DELIVER(test 58.11 대 59.56) · MCubeS(결측 54.09 대 54.27)에서도 결측을 올리지 못했다.
- user 지시("sga 관련 모델 분석결과를 통한 추가구조안")로 제안서를 썼다: `decisions/2026-12-21-sga-reliability-supervised-exchange-proposal.md`. 신뢰도를 깨끗한 입력과 손상 입력의 백본 특징 거리로 직접 감독하고, 그 신뢰도가 잔차 세기가 아니라 센서 간 값 혼합의 무게를 정한다. 복원 감독 팔을 따로 둔다. 문헌 조사 세 축(기제 · 선행 · 벤치 수치)을 반영했다.
- 같이 확인한 것: DELIVER 에서 한 모델에 센서 일부만 남긴 값이 그 센서만으로 학습한 전용 모델과 같거나 높다(DRN-261208-01: RGB 단독 test −0.04, RGB + depth +1.48). 9월의 게이트 계열 세 번(품질 머리, 품질 인식 융합, 감독 없는 게이트)과 함께 "기제는 서도 점수 여지는 작다"는 예측을 제안서에 미리 적었다.
- 구현(코딩 워커 작성, 이 세션 검수, 독립 검수 통과): `MODEL.SGA` 의 `REL_HEAD` · `REL_TARGET` · `REL_SUP_W` · `RESTORE_W`, `EXCHANGE: reliability`, 학습기의 `sga_clean` 전달, `tools/sga_rel_stats.py`. 기존 설정의 state_dict 는 변경 전과 같다. GPU 실행은 미확인.
- 등록(모두 idea, 기동은 user 확인 뒤): DRN-261221-01(팔 A, 신뢰도 감독 교환), DRN-261221-02(팔 B, 복원 감독 추가), DRN-261221-03(여지 확인: MUSES 에서 RGB 없이 학습한 전용 모델).
- user 요청으로 설명용 아티팩트를 만들었다(기존 시도의 분석 포함): https://claude.ai/artifact/NYnpukj78dma7Fk1ntC2x3
- 정정: 제안서 6절의 여지 확인 런 읽기 기준을 등록부(DRN-261221-03: RGB 없는 7조합 평균의 차 +1.0 / +2.0)와 맞췄다. 초안에는 "세 센서 조합 58.20 대비 +1.0 / +3.0"으로 적혀 있었다. 결과가 나오기 전의 문서 정정이고 등록부 기준은 바꾸지 않았다.
- 서버 조회(17:48 ~ 17:51, 읽기 전용): 빈 GPU 없음(levine GPU 7 은 17:39 에 비었다가 9분 뒤 다른 사용자가 사용). drone-demo 는 값 교환 판(DRN-261217-01) 강건 평가가 MUSES 화소 무작위 지움 45조합 중 21번째(조합당 15분)이고 디스크 여유가 660MB, amphibious-demo 는 다른 프로젝트 학습이 쓰고 디스크 여유 4.4GB, hpca100 은 포트 31393 · 31599 모두 연결 거부, levine 에는 MUSES 데이터가 없다.
- 이 세션의 정정: "강건 평가를 지움 비율 0.5 까지만 하고 중단"을 권고했으나, 그 평가가 user 가 monitoring 세션에 직접 요청한 수치라는 답(monitoring)을 받고 철회했다. 권고 = 끝까지 두고 그 사이 디스크를 확보한 뒤 체인으로 잇는다.
- user 동의(이 세션에 직접, "응 그렇게 진행해줘"): ① 팔 A(DRN-261221-01) · 팔 B(DRN-261221-02) · 여지 확인(DRN-261221-03) 기동을 monitoring 에 요청 ② drone-demo 에서 NAS 사본인 `ckpt_diag` 22G 삭제, 12월 학습 출력 폴더는 최고 체크포인트를 NAS 로 옮긴 뒤 나머지 삭제. 세 항목을 queued 로 올리고 manager 에 launch_request 를 보냈다(`20261221-175945-launch_request-bd2d741a`). 순서 = drone-demo 에서 강건 평가 → 출처 무게 통계(analysis) → 팔 A → 팔 B → 여지 확인.
- 순서 변경(user 직접 답 "팔 A 먼저 돌리도록 요청해줘"): 이 세션이 DELIVER 공개 벤치 키트 소요를 1.5 ~ 3시간으로 잘못 추정해 "팔 A 시작 12-22 02 ~ 04시"로 보고했으나 monitoring 확인으로는 약 13시간이었다. 정정해 다시 물었고 user 가 팔 A 를 먼저 돌리도록 정했다. drone-demo 순서 = 값 교환 판 MUSES 화소 무작위 지움 평가(끝까지) → 팔 A → DELIVER 공개 벤치 키트 → 팔 B → 여지 확인. manager 에 요청(`20261221-180528-request-5cb722ee`): 강건 평가 스크립트의 부모 프로세스만 종료해 DELIVER 부분이 이어지지 않게 한다.
- 아직 user 확인을 받지 않은 것: 종료 규칙(두 팔이 모두 점수 기각이면 계열 종료), 판정 기록 9건.

## 2026-12-17 — 구조 안내 어댑터(SGA): MUSES 결측 표의 해상도 불일치 정정, 센서별 안내 판 결과 (세션 "mmsam | manuscript discussion", method)
- 발견(ISSUE-043): 전 센서 SGA 의 MUSES 결측 표만 평가 1024 였고 단일 패스와 다른 판은 1536 이었다. 같은 해상도(1536)로 다시 재니 결측 15조합 +0.33(이전 읽기 +1.72), RGB 없는 7조합 +1.29(이전 +4.28)다. 12-16 history 절의 "결측 이득은 RGB 흐름에 건 어댑터에서 나온다"는 틀렸다.
- 같은 해상도(1536)의 다섯 판: 단일 패스 82.06 / 64.67, 전 센서 SGA 81.33 / 65.00, RGB 제외 81.35 / 64.27, RGB 전용 82.03 / 64.96, 센서별 안내 81.75 / 64.90(공식 val / 결측 15조합).
- DRN-261216-01(RGB 전용)과 DRN-261216-02(센서별 안내)는 사전 반증 조건에 해당한다. 판정 제안 = 기각, user 확인 대기. 근거 `tasks/DRN-261216-01/analysis.md`, `tasks/DRN-261216-02/analysis.md`.
- 센서별 안내 판의 기제 측정: 머리는 수렴하지 않았고(퍼짐 1.1 이상) RGB 가 빠지면 네 센서의 안내가 모두 바뀐다(0.79). 정보는 전달됐으나 예측은 공유 안내판보다 좋아지지 않았다.
- 도구: `tools/module_ablation.py --zero-modals`(5898a1b). DRN-261216-02 의 기준을 결과 전에 같은 해상도 규칙으로 고쳐 남겼다(`lab-plan edit`).
- 넘긴 inbox: manager `20261217-055854-request-a22fbcdc`, specialist-paper `20261217-055929-note-1fdb846f`.
- (오후) user 지시("1,2랑 유사한거같은데 fable 사용해서 비교해봐")에 따라 "한 센서가 다른 센서에 영향을 주는" 두 안을 비교했다(`decisions/2026-12-17-sga-cross-sensor-influence-options.md`). 값 교환은 다른 센서의 어댑터 적용 전 특징을 받는 센서의 병목에 위치별 무게로 섞고, 세기 합의는 각 센서의 보정 세기만 센서 축 softmax 로 묶는다. 세기 합의는 값 교환의 일부이고 가설 대장 H32 의 재시도 금지 문구에 해당한다.
- 구현(develop 1b702f3): `MODEL.SGA.EXCHANGE`(none|guided) · `RES_GATE`(none|sensor_softmax), 분석 토글 `sga_xchg_off` · `sga_gate_off`. 기존 설정 10종의 state_dict 는 변경 전과 같다. CPU 검수와 독립 검수 통과, GPU 실행은 미확인.
- 등록: DRN-261217-01(값 교환, MUSES 4센서 ViT-L s2, queued, 기동 요청 inbox manager `20261217-173233-launch_request-a908e89a`), DRN-261217-02(세기 게이트, idea, user 동의 전 보류).

## 2026-12-16 — 구조 안내 어댑터(SGA): RGB 제외판 기각, 진단 정리, 센서별 안내 판 구현·등록 (세션 "mmsam | manuscript discussion", method)
- user 가 이 세션을 method 로 지정했다("너가 메소드 세션이야 너가 하면 되"). `meta/roles.md` 에 반영.
- 판정: DRN-261215-02(어댑터를 RGB 흐름에서 뺀 판, MUSES ViT-L s2) = reject. 사전 기각 기준 해당(공식 val 81.35 ≤ 81.5). 근거 `tasks/DRN-261215-02/analysis.md`.
- 진단(manager 측정): 센서가 모두 있는 MUSES 입력에서는 어댑터를 전부 끄거나 지점 하나만 꺼도 예측이 그대로다(|Δ| ≤ 0.19, 일치 0.99 이상). 정상 입력 손실은 함께 학습된 가중치에 있고, 결측 이득은 RGB 흐름에 건 어댑터에서 나온다. DELIVER ViT-L 3시드의 test 평균 차이는 +0.03 이다(DRN-261214-02, 판정 전).
- 구현(develop 97cdb1d): `MODEL.SGA.OFFSET_HEAD`(오프셋·변조 머리를 센서별로) · `GUIDE_WEIGHTS` · `GUIDE_CONTRAST`(센서별 국소 대비를 머리 입력으로). 측정기 `tools/probe_sensor_reliance.py` 에 센서별 안내·안내 반응 행렬. 기본 설정의 state_dict 는 변경 전과 같다.
- 사전 측정(CPU, 학습된 stem): 구조 특징을 섞는 센서 선택 무게는 약한 센서를 알려 주지 못한다(DELIVER ViT-L s902 의 c3 에서 depth 0.98, depth 를 0 으로 채워도 0.95). 국소 대비는 0 으로 채운 센서·영역에서 −1 이 된다. 초안의 "변조의 센서 축 정규화"는 어댑터 안의 정규화가 효과를 지워 넣지 않았다. 근거 `tasks/DRN-261216-02/plan.md` 3절.
- 등록: DRN-261216-02(센서별 머리 + 국소 대비 입력, MUSES 4센서 ViT-L s2, queued). manager 가 drone-demo 대기열에 넣었다(DRN-261216-01 평가와 RGB 입력 0 진단 뒤).
- 넘긴 inbox: manager `20261216-150516-launch_request-fb5c9d93`, notion `20261216-150543-notion_sync-edc1f0a9`. 닫은 inbox: method `20261216-133425-request-c6848a6f`.
- 문헌 확인: FuseAdapt(arXiv 2610.21779) Figure 2(a) "Semantic Anchor-Guided"는 그 논문의 제안이 아니라 기존 방법(Any2Seg, text embedding 기준점 정렬)의 도식이다. 그 논문의 제안은 FFN 저랭크 잔차의 라우팅 교환과 PMM(가린 센서의 표현을 보이는 센서에서 예측하는 학습 전용 목표)이다.

## 2026-10-22 — ReliaDINO RGB 단일 모달 항등 융합 수정
- `semseg/models/reliadino/fusion.py`에서 단일 센서의 교차주의·veto·라우터를 우회하고 `feats[0]`을 반환한다. 4모달 계산은 빈 `others`·veto 조건 가드 외에 그대로 유지한다.
- CPU 스모크 `tools/smoke_fusion_single_modal.py`: E1 기반 단일 모달 eval 출력·train 역전파/LoRA gradient 및 4모달 eval 확인. 지정 명령에서 `SMOKE OK`.

## 2026-10-15~17 — 서버 저장공간 정리: 비-best 웨이트·홈 디렉터리 이관 (user 지시)
- 사용률 90% 이상 볼륨(lecun·bengio·levine·jarvis·hinton)과 `/ailab_mat2/personal/jemo_maeng`의 끝난 런 비-best 웨이트(top2~5·test-best·last·중간 에폭) 3,941개·약 4.0TB를 drone_nas `nonbest_weights_archive_20261015/`로 검증 이관(묶음별 md5 대조 후 원본 삭제, 실패 0건). top1·best·제출물·데이터셋·실행 중 런은 남김.
- 홈 디렉터리(OS 볼륨) 전수조사 후 jarvis·hinton 홈의 웨이트·덤프를 이관: 필요(top1·best 59개, hinton YOLO last.pt·로그 644개) → ailab_mat2 `home_offload_20261016/`, 중요하지 않음(중간 에폭·특징 캐시 22,709개, 평가 예측 PNG 227,512개) → drone_nas `home_offload_20261016/`. jarvis 홈 599G → 96G, hinton 홈 333G → 40G.
- 기록: `infra/server-storage-map.md`(신설, §5 결과·§6 홈 조사·§7 홈 이관), `infra/artifact-locations.md` §2c, 도구 `scripts/nas_verified_move.sh`.

## 2026-10-01 — P56-B/C 기동 상세 (감시 세션, current.md 8KB 상한 준수 위해 여기로 이관)
- (2026-12-17 에 current.md ④ 의 "실행 중" 줄을 그대로 옮김. 세 실험은 10-04~08 에 종료 · 기각됐다) P56-A(모달충돌학습) hpca100 s821 GPU1(ep20)·s902 GPU2(ep17) — ISSUE-040(2장 DDP 정체)로 10-01 10:02 1장 원복, ETA 10-03 22시경. P56-B(거리조건화attn) s821 hpca100 GPU3·s902 yeon GPU1. P56-C(상태조건부LoRA) s821 yeon GPU0·s902 yeon GPU2. 설계서 decisions/2026-09-30-p56-bc.
- **P56-C 시드821**: yeon GPU0 최초 기동(09-30 21:4x KST)이 교사 아키텍처 버그로 무효 — 교사가 학생과 같은 state_routed 아키텍처로 빌드돼 블록7~24 LoRA 없이 로드(`missing=151 unexpected=72`), KD 목표 오염. `train_reliadino.py` 수정(교사는 항상 E1 아키텍처로 빌드, 키 불일치 시 즉시 RuntimeError, `tools/tests/test_teacher_arch.py` 추가, develop 1f9b83a) 후 같은 GPU0에서 kill+재기동(22:31 KST), `missing=0 unexpected=0` 확인. 무효 런 산출물은 `..._P56C_invalid_teacher_20260930`로 보존(삭제 안 함). P56-B는 교사 missing=2(RangeBias만 빠짐, λ≈0)라 애초 유효, 영향 없음.
- **P56-B/C 시드902**: 생각정리 세션 지시(10-01) — "둘째 시드는 P56-A 판정 뒤" 게이트는 GPU 부족을 전제로 한 순서였고, yeon에 7장 빈 GPU가 생겨 사전등록·레시피 그대로 2시드 평균 판정으로 앞당김. config는 hpca100 seed902 원본(이미 존재)에서 SAVE_DIR·DATASET.ROOT·TEST.FILE·TEACHER_CKPT 4키만 yeon 경로로 교체(YAML dict 비교로 그 외 키 동일 검증, develop eb28f76). yeon 체크아웃에 unstaged 핵심 모델 파일(encoder/fusion/model/train_reliadino) + untracked `p56c_router.py` 등이 있어(판정 세션 확인: 전부 develop에 이미 있고 파일단위 전송본이라 untracked로 보일 뿐) git merge 대신 config 2개만 scp로 전송. P56-B s902 yeon GPU1, P56-C s902 yeon GPU2, 04:11:03/04:11:08 KST 기동, 교사 로드 `missing=0 unexpected=0` 양쪽 확인, 검증 4항목(파라미터 수·에러 없음·iter 전진·GPU 활성화 메모리) 전부 PASS.
- **N-RGBX-T**(DRN-261001-02): bengio 최초 1GPU×3병렬로 잘못 기동(04:21:38 KST) → 생각정리 세션이 user 직접 승인으로 4GPU DDP 순차연쇄 지시 → 65초 시점 kill(손실 없음) → GPU1,2,3,5 DDP 연쇄 재기동(04:25:48 KST, tmux `n_rgbx_t_chain`). eff-batch 16은 train_reliadino.py가 world_size로 accumulation을 자동 계산(`ceil(16/(BS×world_size))`)해 config 수정 불필요, BS=1 그대로 유지.

## 2026-10-01 — 기준선 강건 판정 반영·후속 계획 사전등록 (생각정리 세션)
- DGFusion (a)·(b) 같은 프로토콜 강건 측정 판정(DRN-260930-02 adopt): Q2 3시드가 (b) 대비 clean +1.8·EMM +2.5·depth 부분 저하 절반·노이즈 저하 1/2~1/4. 아키텍처 아티팩트 v9 에 기준선 행 반영, current.md 8KB 이하로 정리.
- 후속 사전등록: N-RGBX-T(E1 2모달 교사 3런, DRN-261001-02) · MUSES 기준선 공식 가중치 재현(DRN-261001-01) · CAFuser (b) 재개 queued(DRN-260926-58). 판정 대장 2026-10-01 행.
- P56-B·C 시드902 yeon 기동 확인(감시 세션, 교사 0/0). bengio 유휴 배분은 user 결정 대기.

## 역시간순 진행 로그 (History — 2026H2)

## 2026-09-24~29 — R1·Q3 종료, Q2 바탕 레시피 채택, P55 게이트 검토, P56-A(모달 충돌 학습) 기동

- 🔴 아래 09-23 절 제목의 "R1이 DGFusion 초과"는 **철회**됐다(두 사본 중 한쪽·비정본 얇은 객체 정의에 근거). 3시드 최종은 24클래스 Δ −0.09 로 기각.
- 판정(근거 = judgment-ledger 09-23~29 행): R1 기각 · Q1/Q3(합성 열화 감독 품질 헤드) 종료 · Q2(두 패스 + 동결 E1 교사 증류) 강건 축 3시드 통과 → 이후 카드의 바탕 · E1-shared(공유 LoRA) 게이트 통과·단독 채택 보류 · MUSES PhysAug-off 3시드 공식 val 82.30±0.14.
- 분석: 기준선(DGFusion·CAFuser)과 우리 Q2 모두 야간·저노출에서 RGB 의존을 줄이고 depth 의존을 늘린다(Q2 val: −RGB sun −8.62 → night −5.15, −depth −3.87 → −10.07). 외부 prior 가 없어도 이동이 생긴다. 조건별 오라클 순 여유 1.1~1.8.
- P55(무감독 다중 블록 게이트, 분할 손실만): 게이트 값은 조건에 따라 달라졌으나 legal v2 이득 없음(val 68.62 / test 57.59).
- user 승인 09-29: P56 세 카드(A 모달 충돌 학습 · B 거리 조건화 attention · C 환경 조건 LoRA 전문가 혼합), A 부터. 코드 develop 병합(9e313c0), hpca100 시드821 기동(07:08 UTC).
- 코드·도구 추가: `tools/oracle_headroom_probe.py` · `tools/probe_quality_blocks.py` · `tools/mm_eval_v2.py` · `semseg/models/reliadino/p55_gate.py` · `tools/train_p55_gate.py` · `semseg/datasets/degrade.py`(충돌·반사광 연산) · `tools/viz_conflict_aug.py`.
- lab-plan: DRN-260929-01(P56-A) running, 판정 5건 기록(DRN-260926-60·61·63·231·232).
- hpca100 체크포인트 이관(user 승인 09-29): 32개 59.7G 를 NAS `ckpts/hpca100_archive_20260929/` 로 옮기고(파일별 크기·md5 대조 후 서버 삭제) 3개는 사본만 생성. 여유 46G → 99G. 위치 대장 = `infra/artifact-locations.md` 2b 절 + NAS `MANIFEST.tsv`.
- 구조·노벨티 정리 페이지 발행: https://claude.ai/artifact/Am5i5hF7CuPQCRuJWibNwc (원본 `docs/2026-09-29-reliadino-architecture.html`).

## 2026-09-23 — R1/R2 스크린 legal v2 확정(R1이 DGFusion 초과) · ZCode→클로드코드 인수인계

> **인수인계 정본 = [handoff-2026-09-23-zcode.md](handoff-2026-09-23-zcode.md)** — 사고·재개·결과·남은 일·경로 전부 거기에 있다. 아래는 요약.

- ⚠️ 생각정리 판정(09-23): "DGFusion 초과" 문구 철회 — 같은 시드의 R1 이 두 사본(jarvis test 56.58 / hpca100 56.80)으로 존재하고 유리한 쪽만 고를 수 없음, 얇은4 56.39·50.81 은 TrafficSign 을 넣은 비정본 정의(정본 = Pole·Pedestrian·Static·TrafficLight). 판정은 3시드 후([judgment-ledger 09-23 행](../experiments/judgment-ledger.md))
- **R1 legal v2 확정: test 56.80 · val 69.09**(24클 56.65·얇은4 56.39) — 짝(E1 스크린 55.94/68.56) 대비 **Δ +0.86/+0.53, DGFusion 56.71 초과**를 40ep 스크린에서 달성.
- **R2 확정: test 56.56 · val 68.88**(24클 56.46·얇은4 50.81) — 짝 대비 +0.62/+0.32. 단 얇은4(TrafficLight 27.11)에서 R1에 크게 밀림 → 손실 재가중만으로 윤곽 결함 못 막는 방증.
- **E1-shared s821 완주**(best 65.72@35 trainer) — 부진, legal·RMM 검정 전 판정 불가. **e1scr_s903 완주**(65.80@40). **muphys_826 기동**(jarvis 1,2). Q2/Q3는 ~ep32-34, 완주 오늘 밤~내일 새벽.
- 사고 1건: R2 재채점 config YAML 들여쓰기로 즉사 → 그룹 tee 패턴으로 수복(상세 handoff §5).
- 가용 GPU: hpca100 1,2,3 전부 해방 · jarvis 3,5,6,7 해방.

## 2026-09-22 — yeon 리부트 사고·중단 런 재개 / hpca100 죽은 세션 원상 복구 (ZCode 코딩 세션)

> **user가 09-23 15:00 에 클로드 코드에서 업무 재개 예정** — 이 날짜 이하 항목이 그 인수인계 기록이다. 상세 = [experiments/monitor-log.md](../experiments/monitor-log.md) 2026-09-22 엔트리 · [experiments/plan.md](../experiments/plan.md) GPU 표·"실행 중" 표(17:50 갱신).

- **yeon 리부트 사고**(12:55 셧다운 → 13:28 부팅, 원인 미확인): tmux 전소실로 muphys_824·825(MUSES PhysAug-off 공정선, ep75/300)·e1scr_s903(E1 40ep 스크린 시드903, ep20/40) 사망. ckpt 는 전부 보존(매-에폭 원자적 `last_checkpoint.pth`). **GPU0-3 을 sangtae_park(dice-rl)이 리부트 직후 선점** → GPU4-7 만으로 17:39 muphys_824·825 AUTO_RESUME 재개(~09-25 오전 완주 예상, tmux `muphys_824`·`muphys_825`). **e1scr_s903 만 미재개** — ckpt 보존, jarvis 빈 슬롯(GPU 1·3·5·6·7)에 옮겨 재개 가능(승인 대기).
- **hpca100**: user가 09-21 새벽(06:40/07:05)에 직접 종료한 **R1(BOUNDARY_REFINE)·R2(COMPONENT 손실) 40ep 스크린을 17:40 원상 재기동**(tmux `r1_s821` GPU1·`r2_s821` GPU2) — ckpt 가 서브디렉터리 안에 살아 있어(초기 "무ckpt" 판단은 1단계 ls 만 봐서 놓친 오류) **ep38/40 부터 재개**, 당일 저녁 완주. config = hpca100 `/home/jovyan/SSDb/jemo_maeng/queue_cfg/cfg_{R1,R2}_hpca100.yaml`(DELIVER 로컬 경로·BS2 원복).
- 🔴 **ISSUE-038 등록**: hpca100 repo(오래된 cddc319)의 R1/R2·QAF 구현이 **미커밋 로컬 수정**(fusion·model·train_reliadino +566줄)으로만 존재 — **pull 금지**, develop 커밋 시급.
- **jarvis**: P54 **Q2(증류 대조군)·Q3(QAF 본 카드)** 생존(09-21 저녁 기동, Q2 가 policy ban:0 GPU0 에 있음 — 확인 요청), probe_quality_head 21h+ 실행 중(Q1b-2 결과 회수 필요). **DGFusion 기준선 (b) 열화 재학습 09-22 02:47 완주**(200k, `model_final.pth`, `/SSDb/jemo_maeng/dgfusion_train/`) — val-best 사후 스윕 대기.
- 대기 목록: e1scr_s903 재개(jarvis) · muphys_826(autoplace queue) · E1-shared 3시드 스크린(config 9종 중 미기동분) · DGFusion (b) val-best 스윕 · DELIVER 넷째 페어(시드4 3런) 판정.

## 2026-09-18 — current.md 재설계로 이관된 내용

> 아래는 2026-09-18 current.md 재설계(감사 R2·권고 #11·#13 — 60줄 스냅샷으로 축소) 때 내용물을 걷어내며 **그대로** 옮긴 구 스냅샷 본문이다. 수치·판정의 정본은 [headline.yaml](../experiments/headline.yaml)·[protocol.md](../experiments/protocol.md)·[judgment-ledger.md](../experiments/judgment-ledger.md)로 이관됐다(이하 구문은 당시 기준).

> **역할**: 프로젝트 **현재 상태 스냅샷의 단일 출처(single source of truth)** — 매 갱신 시 아래 스냅샷 블록만 덮어쓴다.
> 날짜 붙은 진행 엔트리(📝/🏆/⚠️/🛠)는 **이 파일에 쌓지 말고** [history-2026H2.md](history-2026H2.md) 최상단에 append한다 (2026-08-08 재확립 — 이전에 22개 엔트리가 여기 적층돼 스냅샷 기능을 잃었던 사고의 재발 방지).
> 과거 이력: [history-2026H2.md](history-2026H2.md)(2026-07-01~) · [history-2026H1.md](history-2026H1.md)(~2026-06-30)

# 프로젝트 현황 (Project Status)

> 최종 업데이트: **2026-08-08** (스냅샷 전면 재작성 — 문서 정리 경위는 history 2026-08-08 엔트리 참조)
> 📊 **사용자용 상황판(artifact)**: https://claude.ai/code/artifact/11924e8a-12fc-4dbc-a174-ead7259b0228 — 갱신 규약 [meta/conventions.md](../meta/conventions.md) §4 (판정 변화 시 `meta/status-report.html` 갱신 + 동일 URL 재배포)
> 📓 **노션 논문 페이지(랩 공용, 2026-09-08 리팩토링)**: https://app.notion.com/p/gistailab/Drone-Object-Detection-for-RGB-IR-Fusion-33d05310a165408ab0b8ec4427d1fe2c — §4(일일 카드)·§6(한 것/할 것)은 [experiments/plan.md](../experiments/plan.md)와 같은 날 동기화(CLAUDE.md §3 상시규칙). 빌더 = `.claude/skills/notion-experiment-log/paper_page_builder.py`(절 단위 교체, 멱등) + `paper_page_charts.py`(차트 7종).

---

## 📌 현재 상태 스냅샷 (CURRENT — 여기만 읽으면 됨)

**연구 정체성 (2026-08-08 개정)**: 계보 12세대의 공통 가설은 "모달 신뢰도/유용도에 따른 적응적 가중". 검증 결과 — **추론 경로 안의 가중(학습 게이트·SoftMoE·RBMA attn-bias·추론 재가중)은 전부 반증**됐고, 성능을 실제로 움직인 축은 ① frozen 백본 + per-modal LoRA(SAM2→DINOv3, 계보 최대 단일 변수 +11.6) ② 트렁크 rank 복원(P39.1 gated-MLP+VICReg) ③ **학습 전용 손실**(P46-C3 prototype, deep supervision)이다. 구 정체성 문구(RBMA attn-bias)는 폐기 — 근거는 [decisions/2026-08-08-condexpert-adapter-probe-proposal.md](../decisions/2026-08-08-condexpert-adapter-probe-proposal.md) §1과 SOTA 진단 artifact(2026-08-08).

**🎯 공식 목표 (user 2026-07-03 설정, 기준선 2026-08-08 갱신)**: ① **Seg = 논문 publish** — DELIVER 현행 SOTA = **MM SAM-adapter val 69.60 / test 57.35** (구 기준 DGFusion 66.51/56.71은 이미 상회); MUSES test SOTA = **GtA 82.39(camera-only)**, 융합계보 기준 DGFusion 79.5. ② **Det = 국책과제 mAP50 0.85 — 달성 완료**(0.9321). ③ MULTIAQUA 확장 예정.

### 벤치별 현재 최선 (legal 프로토콜: val-best 또는 final-iter만, test-best 금지)

> 🔴 **2026-09-16 갱신 — DELIVER legal val 내부 최고 = 67.89** (E1 확정 런 시드3, val-best `epoch70_68.53_top1`, 1024·BS1 로드 0/0, 카드 §5-29).
> 기존 67.74(P36 fair)를 대체한다. SOTA 대비 **−1.71**(MM SAM-adapter 69.60 기준) · 괄호로 −0.90(CAFuser-CAA 68.79 기준).
> ⚠️ 단일 시드이고 **확정 판정 전**이다 — 같은 코드 매칭 기준선 C3-only 902·903(09-17 완주) 뒤에 3페어로 확정한다.
>
> 🔴 **2026-09-16 체크포인트 선택 규칙 고정(생각정리 판정)**: 벤치 표의 1차 수치는 **학습기 val-best(top1) 체크포인트**로 고정한다.
> 이유 = 일일 카드와 E1·E13 확정 판정(§5-24 포함)이 모두 이 규칙이고, 공개 기준선도 학습 루프 안의 val 로 고른다(CMNeXt val-best · CAFuser·DGFusion final-iter).
> 이 규칙으로 **DELIVER test 우리 최고 = 56.99**(P46 C3-only 본런 ep70, 768 학습·1024 평가, 우리 하네스 native-GT·BS1; CMNeXt 식 리사이즈 GT 로도 56.99 동일) 🔴 **각주(2026-09-17 user 질문 반영): 이 56.99 본 런은 시드 고정 기능이 없던 시점의 무작위 시드 런이다.** 같은 코드로 시드를 고정해 다시 돌린 런들은 이 값을 재현하지 못했다 — 정본 하네스 val 재선택 규칙(N6)으로 5시드 평균 **54.39±0.76**, 학습기 val-best top1 규칙으로 5시드 평균 **53.83**. 즉 56.99 는 단일 런의 상단 꼬리이지 재현된 수준이 아니다. → **DGFusion 56.71 대비 +0.28 · MM SAM-adapter 57.35 대비 −0.36**. 5시드 평균은 이 규칙으로 53.83(24클래스 54.66).
> P34 56.62 는 더 이상 최고가 아니다. N6 legal-val 재선택 수치(평균 54.39 · 최고 55.29)는 **규칙 이름을 붙여 보조로만** 병기한다 — 결과를 보고 유리한 쪽을 고르지 않기 위해 규칙을 하나로 고정한다.
> **MUSES 공식 test 79.29 ± 0.71(P39.1-rank 3모달, 시드2·20260825, PhysAug-on 레시피), best 단일 런 79.788. 융합 계보 최고 DGFusion 79.5 대비 mean −0.21, best +0.29.** (생각정리 판정 2026-09-18: 08-20 원칙 "mean±std 주 + best 병기 + 비교 비대칭 명시" 적용. "융합 계보 1위"는 best 단일 런 한정 각주로 내리고 본문 주장에서 제외.) best = `jarvis_muses_rgbel_P39_1_rank_seed2`(val-best 82.62@ep208), 둘째 시드 = 20260825(공식 val 81.47, ep168) test 78.786, 판독 `experiments/analysis/2026-09-18-muses-official-test-p39_1-seed20260825.md`. GtA 82.39 대비 best −2.60. 79.025(P38-m2f)는 7월 기록이다. ⚠️ 이 헤드라인 레시피는 **PhysAug-on**이라 공정선(카드 §3.5-1, PhysAug-off 통일) 밖 — 공정선 안의 헤드라인은 PhysAug-off 풀 런 셋(E7·E1M·E13M)의 공식 val 최고를 test 제출(user 승인 후)해 얻는다. 시드 20260824 재학습은 하지 않는다.


| 벤치 | 우리 최선 | vs SOTA | 판정 |
|---|---|---|---|

> 🔴 **모달리티 정합 비교(2026-09-17, user 지적 반영)** — 우리는 벤치의 모달리티를 전부 쓴다. 1차 비교 = 같은 모달리티 집합 방법, 2차 = 적은 모달 방법.
>
> | 벤치 | 우리 최고(모달·시드) | 같은 계열 최고 | 격차 | 적은 모달 최고(2차) |
> |---|---|---|---|---|
> | DELIVER test | 56.99, 4모달, 단일 런(5시드 평균 53.83) | DGFusion 56.71, 4모달 | +0.28 | MM SAM-adapter 57.35, RGB+D |
> | MUSES test 공식 | 79.29 ± 0.71, 3모달, 2시드(시드2·20260825) 평균 · best 단일 런 79.788 · PhysAug-on | DGFusion 79.5, 4모달 | mean −0.21 · best +0.29 | MM SAM-adapter 81.07, RGB+L · GtA 82.39, 카메라 단독 |
> | MCubeS | 58.07, 4모달, 3시드 | StitchFusion 55.9, 4모달 | +2.17 | — |
>
> 세 최고치는 구조(ReliaDINO P39.1 트렁크)는 같으나 손실 설정이 다르다(DELIVER C3 on / MUSES·MCubeS C3 off — MUSES C3 mfeat λ0.2 −0.97, MCubeS C3-on −0.24). E1·E13 확정 런은 우리 최고 단일 런보다 낮아 SOTA 거리 게이트(카드 §0-2) 미달. MUSES 200ep 풀 런 셋(기준선·E1·E13, 시드 3407·902)은 09-18~19 완주.

| DELIVER | 🔴 **1차 규칙 = 학습기 val-best top1 (2026-09-16 고정)**: test 최고 **56.99**(P46 C3-only 본런 ep70) · 5시드 평균 53.83(24클래스 54.66) · legal val 최고 **67.89**(E1 확정 시드3, 단일 시드·확정 전) | test: DGFusion 56.71 **+0.28** · MM SAM-adapter 57.35 −0.36 / val: CAFuser-CAA 68.79 −0.90 · MM SAM-adapter 69.60 −1.71 | 보조(규칙명 필수) = N6 legal-val 재선택 평균 54.39±0.76 · 최고 55.29(seed816). 확정 3페어 판정 09-17 |
| MUSES | **P39.1-rank 3모달 공식 test 79.29 ± 0.71**(2시드 평균, best 단일 런 79.788 = seed2 val 82.62@ep208, PhysAug-on) — 정본(79.025 = 7월 P38-m2f 기록) | GtA(camera-only) 82.39 대비 best **−2.60** · DGFusion 79.5 대비 mean **−0.21** / best +0.29 (융합 계보 1위 주장은 best 단일 런 한정 각주) | 정면 돌파 비현실 → 포지셔닝 = 융합 계보 동급 + 악조건 강건성 + 시드 분산 정직 보고 |
| MUSES PQ | things 22.87 / All 35.55 (P47-D1 ep172) | SOTA(CAFuser) 59.26 −23점대 | PQ 축 비교 불가 — limitation 절 소재 |
| **MCubeS** | **통일 레시피(C3-off) 3-seed: 58.07±0.49** {57.93, 57.67, 58.62} — 커뮤니티 표준 test split(102장, 로더 val→test.txt 검증) | published 최고 Mul-VMamba 54.65 대비 **+3.42 / min +3.02** | 🏆 **1등 확정** — 3번째 벤치 첫 진입(2026-08-25~31). C3-on(N4b) = rubber +9.76·overall −0.10(dose-response 적중) |
| Det | D1-recovered(ViT-L) AP50 **0.9321**@ep6 | 목표 0.85 **+0.08** | 종결 국면 |
| MULTIAQUA | P9 ep131 / P22 ep120 M-score **82.10** | (챌린지 종료, 고정) | 고정 |

### 🔴 제안 모델 확정 = RxDINO (P52, 2026-08-31 개정·user 승인) — 세션 재시작 시 이 절이 정본

**RxDINO = 단일-config 자기-적응 처방 멀티모달 세그멘테이션.** 추론 그래프(3벤치 완전 동일) = frozen DINOv3-L + 모달별 LoRA(Q/V r16) + gated-MLP trunk(+VICReg) + SimpleFPN/픽셀헤드(+M2F-lite aux). 학습 전용: ① **C3-adaptive**(train 혼동 EMA→클래스 붕괴점수 s_c→per-class λ_c prototype 당김) ② **UniBal-adaptive**(모달별 aux head 손실갭→per-modal λ_u) ③ **P50 정렬-사전학습 init**(Places365 pseudo-모달, 어댑터만). 벤치별 config 차이 0 — 거동은 λ 궤적으로 창발(G4 게이트). 컨트롤러 구현·검수 완료(`semseg/models/reliadino/p52.py`, `MODEL.C3_ADAPTIVE`/`UNIBAL_ADAPTIVE`, 기본 off=byte-동일).
- **개정 사유**: 구 P52(오프라인 진단이 벤치별 C3 on/off 결정)는 per-dataset 튜닝과 구분 불가(user 지적) → 진단의 온라인화. 정본 = [decisions/2026-08-31-p52-rxdino-adaptive-amendment.md](../decisions/2026-08-31-p52-rxdino-adaptive-amendment.md)
- **게이트(사전등록)**: G1 DELIVER ≥54.95−0.3 · G2 MUSES ≥(UniBal 판정 후 확정)−0.3 · G3 MCubeS ≥58.07−0.3 · G4 λ 창발(DELIVER RailTrack↑/MUSES ≈0·radar λ_u↑/MCubeS rubber↑)
- **노벨티 4축(P51 반증 후 재중심화)**: 자기-처방 학습(H20 dose-response 2/2 적중) · 어댑터-만 정렬 사전학습(H22 +0.74, 미점유) · 소거-증명 체인(믹서 4갈래: 선택 H16·attn H17·평균 H21·결합 H19 전부 폐쇄) · 통일 레시피 일반성(MCubeS +3.42)
- **아티팩트 3부작**: 상황판 🛰️ `11924e8a` · 노벨티맵 🧩 `0a7113b8` · 모델카드 💊 `f396bfe9`(논문구조+SVG 도판4) — 원본 전부 `meta/*.html`(git)
- **측정 정본 프로토콜(ISSUE-033 이후)**: legal = `val.py` native-GT·BS1·**하네스 가드 `tools/eval_harness_guard.py --check` 필수**(8파일 SHA256 동결). ERC(eval_reliadino_ckpt)는 리사이즈-GT 낙관(+2.56)이라 진단용. MUSES 공식 = `tools/eval_muses_official.py`. MUSES 제출 게이트 = 공식 val ≥ 82.62일 때만 1회

### 활성 런 / 대기 (2026-09-02 — 실시간은 plan.md)

- ✅ **P47-2 UniBal 고정런 완주**(yeon 2,3, 2026-09-03 17:16, epoch 300/300): 4모달 laziness 처방 — val-best **82.06@ep164**(게이트 82.62 −0.56), **G2 = 81.42 확정**(공식 harness-guard 재평가 81.72 기준). λ_u 캘리브레이션 완료 — [analysis/2026-09-04-p52-unibal-calibration.md](../experiments/analysis/2026-09-04-p52-unibal-calibration.md)(CAP 기본 2.0→0.7 권고). 사고이력: hpca100 ep174 OOM 크래시(타테넌트)→yeon 무-GC 재개 성공(ISSUE-027로 GC 불가, 전례 기반 22GB 안착)
- 🟢 **N7 VICReg-off 완주**(yeon 0,1, 2026-09-06, epoch 200/200): 컴포넌트 표 마지막 행. val-best 66.56@ep32, test 56.31@ep36(⚠️ test-best — 인용 금지, val-best(ep32) 시점 test 미측정). 총 학습시간 14:49:24, 에러 없음. 중간 궤적이 seed821(VICReg-on)과 동대역 = DELIVER에서 VICReg 순기여 ≈0 가능성
- 🔴 **P50-EXT Phase2 사전학습 — 완주했으나 채택 게이트 기각(REJECTED, user 결정 2026-09-07)**: 사전학습 자체는 2026-09-05 완주(hpca100 1,3, step 375000/375000, 어댑터 226개 텐서 저장). 이후 DELIVER 채택 게이트 파인튠(`configs/hpca100-deliver_rgbdel_P46_c3only_p50ext_seed821.yaml`, hpca100 GPU1,3, seed20260821 매칭) 착수 → epoch30 체크포인트(트레이너 내부 val 65.41)를 조기 추출해 공식 legal test eval 실행(yeon GPU0, harness-guard 통과 확인 후 `val.py --mode test`, 임시 config `configs/_tmp_yeon_eval_p50ext_gate_ep30.yaml`—git 미커밋, yeon 로컬 전용) → **legal test mIoU 53.10**, 게이트 기준(Phase1 legal test 54.95+0.3=55.25) 대비 크게 미달, 무사전학습 seed821 베이스라인(53.57~54.21)보다도 낮음. 근거: 이 실험 계열은 항상 ep30이 트레이너 val 최고점이고 이후 하락하는 패턴이 반복 확인됨(P50-MAP Phase1 게이트도 동일 패턴 → 그때는 ep30이 실제 최종 최고점이었음) → ep30 조기 판정으로 최종 판정을 갈음할 근거가 있다고 보고 user 확인, **user가 "Phase1(프로브) init으로 P52 바로 착수"를 승인(2026-09-07)**. hpca100의 200-epoch 풀 파인튠 자체는 배경 확인용으로 계속 완주시킨다(P52 착수를 막지 않음, 결과가 다르게 나오면 재검토).
- 🔵 **P52 본런 5개 착수**(양대 선행조건 완료 — UniBal 판정 + P50-EXT 판정): hpca100 MUSES seed1(GPU0,2, tmux `p52_muses_s1`, ep19/300 val best 77.16@ep14) · hpca100 MUSES seed2(GPU1,3, tmux `p52_muses_s2`, P50-EXT 게이트런 조기종료로 슬롯 확보, 기동검증 5항목 PASS — iter 26/750→65/750, GPU1,3 util/mem 정상, C3_ADAPTIVE/UNIBAL_ADAPTIVE ENABLE 확인, 에러 없음) · yeon DELIVER seed1(GPU2,3, tmux `p52_deliver_s1`, ep4 val 52.78) · yeon DELIVER seed2(GPU4,5, tmux `p52_deliver_s2`, ep4 val 53.85) · yeon MCubeS seed1(GPU6,7, tmux `p52_mcubes_s1`, ep45 val best 55.27@ep38, 가장 앞섬). 게이트: G1 DELIVER 54.65 · G2 MUSES 81.12 · G3 MCubeS 57.77(모두 −0.3 여유 반영). UniBal 판정=[analysis/2026-09-04-p52-unibal-calibration.md](../experiments/analysis/2026-09-04-p52-unibal-calibration.md)(G2=81.42, CAP=0.7 반영) 완료. **P50 init = Phase1(프로브, 200k, legal test 54.95) 채택 확정**(Phase2 EXT는 위 게이트 기각)
- 🔵 **베이스라인 직접 학습 2건 착수(2026-09-08, user 지시)**: ① **DGFusion Swin-T DELIVER CLDE 공식 설정 재학습**(jarvis GPU1,2,4,5, bs8·LR 1e-4·200k iter, ETA ~1.3일) — 공개판에서 의도적으로 제거된 학습 코드(train_net.py·forward 학습 분기·criterion 유틸 4종)를 CAFuser 대조로 복원해 기동(복원 킷 = `third_party/dgfusion_train_restore/`), 기동검증 통과(iter 전진·loss_depth 0.081 반영·18.2GiB×4). ② **CAFuser Swin-T DELIVER CLDE 대조군 학습**(lecun GPU0,1,2, ⚠️3 GPU 제약으로 bs6·LR 0.75e-4·266,667 iter=총 샘플 동일, ETA ~3일). 목적 = 통계적으로 확실한 재현 수치 확보 후 DGFusion(depth-guided fusion) 한계 분석 → 우리 모델 반영. DELIVER config에선 두 모델 LR 동일(1e-4)이라 아키텍처 차이만의 깨끗한 대조임. registry 행 2건 참조
- 🔵 **E-LoRA arm A(per-modal) r16 착수**(yeon GPU0,1, tmux `elora_a_r16`, 2026-09-07, config `configs/yeon-deliver_rgbdel_P46_ctr_c3only_lam01_seed20260821_elora_permodal_r16.yaml`, develop 커밋 047e951) — 기동검증 PASS(`lora_trainable=6,291,456 total_trainable=57,705,247`, GPU0,1 정상 가동). ⏸ arm B(공유 r16)·arm C(공유8+잔차8)는 미착수(bengio/lecun이 develop 대비 각각 436·190커밋 뒤처지고 타 세션 미커밋 WIP 존재 — yeon/hpca100 다음 해방 슬롯 대기) / N9 정성패키지(rank 스펙트럼·confusion 전후) / N5 TTA
### 논문 트랙 (CVPR 2027 마감 ~2026-11 중순 / RA-L rolling)

- **분기 게이트 = P46 @1024² 판정(08-09)**: 돌파 + 3-seed 재현 → CVPR 도전 / 미달 → RA-L 확정.
- 스토리(2026-08-08 논의): "test 전이 실패는 단일 병리가 아니다 — 클래스축(DELIVER)·조건축(MUSES)은 다른 처방을 요구한다" — 기둥 = per-modal LoRA 트렁크(P39.1) + 학습 전용 prototype 손실(P46-C3) + drop-modal 인과 분석. C3의 MUSES 이식 실패(−0.765)는 대조 실험으로 재활용.
- 🔴 **RA-L 초안(ReliaDINO v1, 볼트 `_paper_submission/`) 재중심화 필요** — 현재 RBMA 중심 서사는 반증된 상태. [research/ral-paper-plan.md](../research/ral-paper-plan.md)의 슬롯 3(MUSES 제출)·5(multi-seed)는 이미 충족됨(문서에 미반영).

### 열린 블로커 / 미결

0. ✅ **DELIVER 채점 프로토콜 확정 완료(2026-08-14)** — MM-SA(현 SOTA)=native GT(**우리와 동일, SOTA 비교 유효**) / CMNeXt·CAFuser·DGFusion 계열=1024-리사이즈 GT(낙관 지표 — 이들 대비 우리 수치는 과소). 잔여 작업 = P46 ep70의 1024-GT 재채점 1건(학습 0, DGFusion 비교 각주용). [analysis/2026-08-14-p49-1-fair-eval-metric-protocol.md](../experiments/analysis/2026-08-14-p49-1-fair-eval-metric-protocol.md)

1. **P48 폐기 판정 재확정 필요** — 08-06 게이트 적용 시점 오류 지적([experiments/analysis/2026-08-06-pq-perclass-vs-instance-density.md](../experiments/analysis/2026-08-06-pq-perclass-vs-instance-density.md)) 후 상위 재판정 기록 없음. 논문 스코프 밖으로 두되 기록은 닫을 것.
2. **C2(MCC) 순기여 미측정** — 유일하게 결과를 모르는 조합 (40GB급 필요).
3. **RGB-D 2모달 fair-eval(학습 0)** — SOTA 최고 구성 대비 직접 비교, 기존 ckpt @1024 재평가만 남음.
4. MUSES RGB-L 2모달 런(~1일) — 상위권 실구성과 직접 비교.
5. 반증 확정(재제안 금지) 목록 = artifact D절: attn-bias 계열·추론 재가중·CEFR·zero-init 잔차·rank/η² 개입·모달 드롭·gradient 균형화·radar(MUSES)·NORM_ALL.

### 산출물 위치 (2026-09-09 hpca100 2차 이관)

- hpca100의 작업 볼륨 `~/SSDb`가 95%까지 차서 학습이 휘발성 `/tmp`로 우회하던 상태를 풀기 위해, 내 체크포인트 158G를 `/drone_nas/.../ckpts/hpca100_archive_20260909/`로 옮겼다(run 단위 tar 15건). **SSDb 여유 121G → 287G**(95% → 87%).
- ⚠️ 정리 중 확인: **일일 카드 E1M(카드 E1의 중간층 4탭 읽기를 MUSES로 이식)이 2026-09-08 22:44에 완주**했다 — 트레이너 val-best **80.64@ep35**(E7 기준선 80.29 대비 +0.35). 공식 native 채점과 판정 기록은 미실시. 이 완주로 **hpca100 GPU 0·3이 유휴** 상태다.
- 🔴 **서버에서 체크포인트가 안 보이면 지워진 것이 아니라 이관된 것이다. 재학습하기 전에 [infra/artifact-locations.md](../infra/artifact-locations.md)를 먼저 확인하라** — 실험별 위치·서버에 남긴 것과 그 이유·복원 명령이 정리돼 있다. 이관 대상 실험 행에는 `experiments/registry.md`에도 표기를 붙였다.
- 보류 상태인 P52 MUSES 시드1·시드2는 아카이브에서 `last_checkpoint.pth`를 서버로 되돌리면 `AUTO_RESUME`으로 재개할 수 있다(11G 기준 약 11분).

### 재현성 규약 (전 세션 공통, 논문 표 작성 시 재검증)

- **test-best ckpt 인용 금지** (철회 사고 2회: P34 57.60, P46 57.05). val-best 선택 민감도 큼(ep20→26에서 test −2.76) → 3-seed mean±std 필수.
- 학습 @768 / 평가 @1024 mismatch는 논문에 명시 (P46 @1024² 학습 완주 시 해소).
- 진행보고 포맷 = user auto-memory `progress-report-format` (2블록 + 벤치 baseline 표).

---


📝 2026-09-18 (판정 반영) — 생각정리 세션 판정 4건 집행: ① N1(MUSES 시드 분산) 카드 정정 채택(공식 test 2시드 std 0.71·범위 1.00, 이후 MUSES test 주장은 2시드 이상 mean±std, 단일 제출은 best 단일 런 표기) ② MUSES 헤드라인 문장 교체 = "공식 test 79.29 ± 0.71(P39.1-rank 3모달, 시드2·20260825, PhysAug-on), best 79.788, DGFusion 79.5 대비 mean −0.21 / best +0.29", 융합 계보 1위는 best 한정 각주로 강등, 공정선 안의 헤드라인은 PhysAug-off 풀 런 셋(E7·E1M·E13M) 공식 val 최고를 test 제출(user 승인 후) ③ 시드 20260824 재학습 안 함 ④ 노션 논문 페이지 §0·§3.6·§4·§6 + 차트(fig1 SOTA 격차·fig3 MUSES 리더보드) 재생성·교체(audit 통과). current.md MUSES 행 3곳 같은 문장으로 갱신.

📊 2026-09-18 — **MUSES 공식 test 시드 분산 첫 실측**: P39.1-rank 3모달 시드 20260825(ep168, 공식 val 81.47) Codabench test **78.786**, 시드2 79.788 대비 −1.00(2점 mean 79.29±0.71). 손실은 clear_day −2.98·snow_night −4.68에 집중, fog_night 69.2(시드2 동수준)·snow 역전 4회·night truck 26.63 병목 재현. 2점 mean은 DGFusion 79.5보다 −0.21이라 "융합 계보 1위"는 시드2 단일 런 기준으로만 성립. 판독 `experiments/analysis/2026-09-18-muses-official-test-p39_1-seed20260825.md`, registry·plan·current·MUSES 인덱스 갱신. 헤드라인 표기(best vs mean±std) 판정은 생각정리 세션에 전달.

🏁 2026-09-14 — **DGFusion 재학습 완주**(yeon, 19:22, 80k 이후 bf16, NaN 0). 정본 final-iter **val 65.62 / test 55.56**(공개 66.51/56.71 대비 −0.89/−1.15), val-best 80k val 66.54 / test 55.68. 20개 ckpt 전부 test 평가(서버 내 `after_train_sweep.sh`가 학습 종료 4분 만에 GPU 4장으로 자동 병렬 평가). 한 런 안에서 후반 test std 0.74·val→test Pearson 0.52 — 공개 단일 수치 56.71도 ±0.7 수준의 선택 잡음을 안고 있다는 근거. 재현 격차 원인(seed·bf16·기종)은 분리 불가. CAFuser(lecun)는 9/15 02:00경 완주 예정, 같은 방식으로 자동 평가 대기.

📝 2026-09-13 (정정) — **DGFusion NaN 원인 확정 = OneFormer `task_mlp` fp16 넘침 → bf16으로 재개.** 오전 NaN 건너뛰기 패치로 yeon 재개했으나 89,855부터 20회 연속 NaN으로 안전장치 종료 — "드문 배치 넘침" 1차 진단이 틀렸음. `act_probe.py`로 체크포인트별 모듈 활성값을 재 보니 `task_mlp` 출력 최대가 52.6k@50k→62.9k@80k로 단조 증가(fp16 최대 65,504의 96%), 입력이 과제 문장이라 입력 무관 → 넘기면 모든 배치 NaN. 가중치는 멀쩡(최대 |57|). `DGFUSION_AMP_BF16=1`(train_net.py opt-in)로 bf16 autocast 전환, 80k부터 재개(10:09, yeon GPU0~3, 0.97 s/iter, 완주 예상 9/14 18:30경). 80k 이후 bf16은 공식 레시피와의 차이로 보고 의무. 부수 발견: 1차 진단의 "BatchNorm 없음"도 틀림(`depth_feature_fusion/concat.py`에 BatchNorm2d). 10k~80k test 전이 곡선 확보(val→test Pearson 0.33, test std 0.64) — registry DGFusion 행.

📝 2026-09-13 — **DGFusion 재학습 yeon 이전 + NaN 대책** (user 지시: "yeon도 비어있으니까 학습에 활용해줘"). 9/9 다른 세션의 "80k 정본 확정·200k 포기" 판단을 완주 재시도로 번복. jarvis는 다른 세션 학습이 GPU를 곧바로 채워 4일간 4장이 한 번도 동시에 비지 않았음. yeon에 복원 킷 셋업 스크립트로 환경을 한 번에 구축(복원 코드 md5가 jarvis와 동일), ckpt 10k~80k 이전(80k md5 일치). NaN 3회(86.5k~87.9k)는 fp16 순전파 오버플로를 detectron2 지표 기록이 학습 종료로 처리하는 구조 문제로 진단 → `detectron2_nonfinite_skip.patch`(NaN 배치만 건너뜀, 20회 연속이면 종료) 적용·스모크 통과. 앞선 registry의 "NaN 4회·86,572 재발"은 로그 중복 계수로 정정(실제 3회, 모두 다른 지점). yeon GPU 0·2·4를 다른 세션 평가가 쓰는 중이라 `dgfusion_wait_and_resume.sh`(빈 GPU 4장 연속 확인 시 자동 재개)로 대기.

### 🎬 2026-09-10 — MULTIAQUA 챌린지 비교 영상 제작 (제출 모델 vs 결과표 최하위)

**요청**: 챌린지에 제출한 모델 기준으로 val·test 추론을 보기 좋게 영상화한다. 윗줄은 RGB·LiDAR·Thermal, 아랫줄은 RGB 위에 baseline·ours·GT를 겹친 화면으로 구성하고, val 50장과 test 50장을 영상 하나로 만든다.

**결정 (user 선택)**: Ours = 최종 제출 #16710(P9 GatedMemorySAM, hardaug8_physaug ep131). Baseline = 결과표 최하위 P8 no-aug(#15509, 야간 증강 없음, M 64.51). 프레임 선별 = 서버 채점 프레임별 mIoU에서 Ours−Baseline 격차가 큰 상위 50장(val 격차 +0.6~+11.9, test 격차 +43.3~+65.7). 영상 안에 "격차 상위 선별"임을 명시했다.

**한 일**: 재추론 없이 두 모델의 제출 마스크(`eval_macvi`, 345장)와 서버 CSV(`frames_*.csv`)만으로 렌더링하는 `tools/render_multiaqua_compare_video.py`를 추가했다(labcode 작성 → 미리보기·코드 검토 → 2차 수정). Thermal은 모델 입력용 `thermal_processed`가 유효 영역에서 8단계 정도의 값밖에 없어서, 원본 uint16 `thermal_camera`를 퍼센타일 스트레칭한 뒤 CLAHE와 INFERNO 컬러맵을 적용하고 센서 시야로 잘라 확대했다. test는 GT가 로컬에 없으므로 GT 칸을 "서버 비공개"로 표시했다. 같은 날 user 요청으로 화면을 다듬었다: 부제를 "MaCVi · MULTIAQUA Challenge — 1st Prize"로 바꾸고, Baseline 라벨에서 "P8 (no night-aug)"를 뺐으며, 인트로에 저자 줄(Jemo Maeng, Sangmin Park, Seongju Lee, Kyoobin Lee†)을 넣고 아웃트로를 없앴다. 또한 val GT에서 라벨이 1~4가 아닌 영역(촬영 보트 등, 챌린지 IoU 계산 제외)을 세 칸 모두 검게 칠해(`--mask_ignore`), 채점되지 않는 곳의 예측이 오답처럼 보이지 않게 했다. test는 GT가 없고 같은 시퀀스(lj4)의 학습 프레임도 없어 이 처리를 적용하지 못한다. 최종본은 1920×1080, 30fps, 3분 23초(한 장당 1.6초)이며, 발행 위치는 `/ailab_mat2/personal/jemo_maeng/src/Project/Drone/drone-memorysam/videos/inference_multiaqua-challenge_gatedmemorysam-vs-p8noaug/`(mp4·사이드카 json·선별 프레임 csv)이다.

**부수 발견 (영상과 무관, 챌린지 종료로 조치 없음)**: P9 제출 config(`configs/eval/levine-multiaqua_rgbtl_P9_hardaug8_physaug.yaml`)는 `LIDAR_SUBROOT: null`이라 `lidar_processed`를 읽는데, 이 폴더에는 **test 프레임이 0/200장**이다. 로더는 파일이 없으면 0 텐서를 넣는다. 실제로 `epoch131_94.41_top1_test_pred_P9/detailed_log.json`에서 LiDAR 특징 크기(`uamm_feature_modulation/lidar/before_norm`)가 200장 전부 1.0627로 동일했다(표준편차 0.0). 따라서 적어도 이 test 예측 로그는 **LiDAR 입력이 빈 상태에서 생성됐다**. 과거 기록의 "test LiDAR UAMM=1.0 고정" 현상과도 맞는다. 제출본 #16710의 마스크가 같은 조건에서 나왔는지는 재추론 없이는 확정하지 못했다. Baseline(MMSamBase)과 P22 config는 `lidar_processed2`(test 200/200장 보유)를 쓴다.

### 🛠 2026-09-09 — hpca100 SSDb 2차 이관(약 148G)과 산출물 위치 지도 신설

**계기**: hpca100의 작업 볼륨 `~/SSDb`(2.0T, 다른 사용자와 공유)가 95%까지 차서 여유가 121G만 남았고, 그 때문에 9월 8일에 기동한 학습 3건(E12·E1M·E2s2)이 SSDb가 아니라 컨테이너 오버레이인 `/tmp`로 우회해 돌고 있었다. `/tmp`는 휘발성이라 산출물을 잃을 위험이 있고, 남은 여유로는 새 실험을 배치하기도 어려웠다.

**확인한 것**: 실행 중인 학습 프로세스의 열린 파일을 직접 조회해 **SSDb의 `outputs/`를 쓰고 있는 학습이 없음**을 확인했다(저장 경로는 전부 `/tmp/jemo_scratch/outputs/`). 따라서 SSDb 쪽 산출물은 학습에 영향을 주지 않고 옮길 수 있다.

**한 일**:
- run 디렉터리 15건(실험 10건 + 스테이징·import 폴더)을 `/drone_nas/.../ckpts/hpca100_archive_20260909/`로 run 단위 tar 총 **158G**를 이관했다. 서버 디스크를 쓰지 않도록 스트리밍 tar(`ssh … "tar cf -" > NAS/<이름>.tar`)를 썼고, 학습을 방해하지 않도록 서버 쪽 우선순위를 낮췄다. **결과: SSDb 여유 121G → 287G(사용률 95% → 87%)**, 레포 디렉터리 123G → 880M.
- 원본 삭제 전 3단계 검증을 모두 통과시켰다 — ① 크기 대조 ② `tar tf`로 끝까지 읽어 구조 확인 + 항목 수를 서버 파일 개수와 대조(14건 일치) ③ 각 tar에서 체크포인트를 실제로 꺼내 md5 대조(14건 일치).
- 스테이징·import 폴더에 섞여 있던 P38 ep156·P39 ep146·4모달 brokenradar ep122와 그 사본 5개가 NAS 정본과 **md5까지 동일**함을 확인했다(`6ba4873c…`·`8d382554…`·`d2a4c493…`).
- 산출물 위치 지도 [infra/artifact-locations.md](../infra/artifact-locations.md)를 신설했다 — 실험별 현재 위치, 서버에 남긴 것과 그 이유(활성 학습 경로·데이터셋·HF 백본 캐시·venv), 복원 명령, 기존 아카이브 색인. 이관 대상 9개 실험 행에는 `experiments/registry.md`에도 표기를 붙였고, NAS 아카이브 폴더에 같은 내용의 README를 두었다.

**부수 확인**: 정리 과정에서 **일일 카드 E1M(카드 E1의 중간층 4탭 읽기를 MUSES로 이식)이 2026-09-08 22:44에 40 epoch을 완주**한 것을 확인했다 — 트레이너 val-best **80.64@ep35**(최종 ep40 80.49), 총 학습 6시간 15분. 산출물이 휘발성 `/tmp`에 있어 아카이브로 회수했다(`…_E1M_COMPLETED_tmp.tar`). 공식 native 채점과 판정 기록은 아직 하지 않았다. 이 완주로 hpca100 GPU 0·3이 비었다.

**사고 기록**: 전송을 `nohup`으로 분리해 띄웠더니 세션이 그 작업을 완료로 처리한 뒤에도 프로세스가 살아 있었는데 `ps`에는 잡히지 않았다. 죽은 줄 알고 통합 스크립트를 새로 띄운 탓에 **여러 프로세스가 같은 출력 파일에 겹쳐 쓰는 상황**이 벌어졌고, 로그에 같은 run의 완료 기록이 두 번씩 찍히고 중간에 잘린 파일(15.3G)이 나타났다. 크기만 대조했다면 정상으로 보였을 것이다. 잔존 프로세스를 로컬·원격 양쪽에서 정리한 뒤 내용 기반 검증(위 ②③)을 추가해 통과시켰다. **장시간 전송은 `nohup`으로 분리하지 말고 세션이 추적하는 방식으로 띄울 것. `ps`에 안 보인다고 죽은 것으로 단정하지 말 것.**

📝 2026-09-08 — **노션 논문 페이지 대대적 리팩토링 + 레포 동기화** (user 지시: "약어 대신 문제·가설·결과를 풀어 쓰고 정량 시각화, related works 보강, plan과 동기화, 항상 최신화 규칙을 CLAUDE.md에"). 노션 `Drone Object Detection for RGB-IR Fusion`(`33d05310…`)을 10절(한눈에 보기 / 문제·목표·프로토콜 / 계보+가설 원장 / 캠페인 실험 노트 3.1~3.8 / 일일 카드 / Related Works 6묶음+정독 TODO / 한 것·할 것 / 검출 / 규약 / 출처)로 재구성, 기존 DB 뷰는 부록으로 보존. 차트 7종(SOTA 격차·DELIVER 캠페인·MUSES 리더보드·E0 프로브·검정력·가설 맵·카드 궤적) 업로드, `audit()` 통과. 수치 출처 = 학습 모니터링·인계중·생각정리 세션 실측(B0 legal test 53.78/val 64.97, E1 ep30 66.88, E2 ep35 67.85, E3 ep20 65.44, E4 ep20 65.70, E7 80.29@40). 레포: plan.md "실행 중" 표 실상태 교체, 카드 문서 §5 결과 표 7행 추가(E4b 신설 포함), CLAUDE.md §3에 노션 동기화 상시규칙 추가. 빌더 = 세션 작업본 `build_notion.py`(절 단위 교체, 재실행 멱등).

📝 2026-09-08 — **DGFusion·CAFuser DELIVER 베이스라인 직접 학습 착수** (user 지시: "통계적으로 확실하게 뽑아 한계분석 후 우리 것에 반영"). DGFusion 공개 저장소는 학습 코드가 의도적으로 빠져 있어(train_net.py 부재, forward 학습 분기 예외 차단, criterion 학습 유틸 4종 미정의) CAFuser 공개 학습 코드를 대조해 복원 — 킷 = `third_party/dgfusion_train_restore/`(복원 train_net.py + 패치 + 실전 검증 셋업 스크립트). jarvis(GPU1,2,4,5)에서 공식 설정 그대로(bs8·LR 1e-4·200k) 기동검증 통과(loss_depth 반영 확인), lecun(GPU0,1,2)에서 CAFuser 대조군(bs6·LR 0.75e-4·266,667 iter=총 샘플 동일 보정) 기동. jarvis 환경 이슈 4종(빌드 격리·gcc12·setuptools·natten SSL 만료) 해결 기록 포함. DELIVER config에선 양 모델 LR 동일 → 아키텍처만의 대조.

📝 2026-09-07 — 일일 사이클 카드 착수: 회고(approach-and-eval-retrospective) → P52 감사(§1~§3.6) → 카드 문서. bengio 신규 클론(/SSDe …-daily)에 B0·E1 학습, E0·E9 학습0 실행. 코드 develop 7d83c11(E0/E9/E1/E2). MUSES PhysAug 공정성 정정(E7) 등재.

## 2026-08-17 ~ 09-02 — RxDINO 성립 아크 (세션 재시작용 종합 연대기)

> **이 엔트리 하나로 8월 하순 캠페인 전체를 재구성할 수 있게 쓴다.** 정본 문서 링크 포함.

**① 방향 전환 (08-17~21)**: P47-D1 공식 test 78.790 폐기(val 과적합 3례째) → P50-MAP(정렬 사전학습) 승인·Places365 200k pseudo-모달 생성 → user "모델 구조 노벨티" 요구 → 오라클 배터리(#13~15b)로 **spatial 선택 축 종결**(H16: 여지 +8.5는 anti-consensus·anti-confidence — 어떤 선택신호로도 도달 불가) → 유일 열린 축 = 인코딩-시간 결합 → **P51-CMLC**(LoRA 부분공간 결합) 하이브리드 승인·구현(GLM)·기동.

**② 측정기 대정비 (08-25~26, ISSUE-033)**: N6 재선택 가드체크가 발단 — **측정 드라이버 이원화 발견**: ERC(리사이즈-GT, 낙관 +2.56) vs val.py(native-GT, 정본). 구 헤드라인 69.44/56.99는 낙관 드라이버 산으로 강등, **DELIVER 정본 = base 66.88/55.18**. H18 재정량화(base outlier +3.7→+1.9, 도구혼용이 과장). 재발방지 = **하네스 가드**(`tools/eval_harness_guard.py`, 8파일 SHA256, legal eval 전 `--check` 필수). BS1 규약. 과거 legal 수치 전수 무오염 확인.

**③ 판정 러시 (08-26~31)**: P51 **반증**(H19: 매칭페어 Δ−0.82, 악조건 최악 → F 기각) — 융합기제 4갈래(선택/attn/평균/결합) 소거 완성. N6 완결(**DELIVER 5-seed 54.39±0.76, best=seed816 55.29**, 선택 아티팩트 2/5런). MCubeS 진입: N4 57.93 → 문헌검증(published 최고 54.65, split 코드검증) → **N4b dose-response 사전등록 예측 2/2 적중**(rubber +9.76·overall −0.10, H20 ✓ — 진단-구동 예측력 실증) → 3-seed **58.07±0.49 = 1등 확정**. MUSES 시드 안정 확정(공식 val {82.13, 81.79, 81.47} spread 0.66). **P50 게이트 통과**(H22: 54.95 = +0.74 매칭통제, N8 재선택 무변화로 최종) — 정보 축 첫 양성. N2 믹서판정(H21: 평균 55.45 ≥ gated-MLP → 트렁크 우위 주장 철회).

**④ RxDINO 확정 (08-31~09-01)**: user "벤치별 토글 불가 — 모델이 자연 학습하거나 일괄 적용" → **P52 개정 = 단일-config 자기-적응**(C3-adaptive: 혼동EMA→λ_c / UniBal-adaptive: 손실갭→λ_u). 컨트롤러 구현·검수·병합(p52.py). 명명 **RxDINO**(user). MUSES 제출 게이트 사전등록(공식 val ≥82.62 시 1회). 게이트 G1~G4 사전등록. E-LoRA ablation 등재(공유+잔차 — 라우팅 아님 확인). UniBal 근거 서지 = UMT(2305.01233)·OGM-GE. 아티팩트: 노벨티맵 v2, **모델카드 논문구조판**(기존문제 P1~P3/방법/실험계획-미실시 명시/LoRA 설계고민 + 눈따라가는 SVG 도판 4장 — fig1-overview/fig2-c3/fig3-unibal/fig4-pretrain.svg, PPT 편집가능).

**⑤ P50-EXT 스케일업 준비 (08-31~09-02)**: 생성기 6모달 확장(편광 = depth→normal→Fresnel proxy, 모델 0회 / NIR = luminance+ExG) → 디스크 캐치로 **uint8 PNG 전환**(450→60GB) → **500k 코퍼스 완성**(200k@SSDe+300k@SSDc, SHA256SUMS 기준선). multi-root 로더(labcode). hpca100 전송(283GB, 4모달만). **Phase2 기동 사고 3건 전부 규명**: (a) accum 등가검사가 post-Adam ill-conditioned → grad-레벨 정본 교체(`--dump-grads`) (b) peer 재현 FAIL의 정체 = **A100 TF32**(ε≈5e-4) → 스모크 CPU 고정 (c) OOM 3연발 = **`--img-size 448` 누락**(768 폴백, 활성화 2.9배). 09-02 기동 성공(19.6GB/rank, ETA 3.7일).

**운영 사고·교훈 모음**: UniBal hpca100 ep174 OOM 크래시+18h 방치 → yeon 무-GC 재개(ISSUE-027 GC 금지, P39.1 4모달 22GB 전례) + **통합 워치독**(런별 수동등록 폐지). GLM 백그라운드 2회 중단 → labcode 포그라운드 전환. 검수 문화 실적: peer의 "보류·보고"가 GC 오지시(ISSUE-027)·BS4 오염·TF32를 각각 차단.

**현 상태 스냅샷 → [current.md](current.md)** · 큐 정본 = [../experiments/plan.md](../experiments/plan.md) · 원장 = [../research/hypothesis-ledger.md](../research/hypothesis-ledger.md)(H1~H22) · 판정문서 = `../experiments/analysis/2026-08-{19,20,25,26,27,31}-*.md`

## 2026-08-12 — ProbeA2 완결: 7B 69.37(+0.18), 표현력 축 소진 확정 (H12 폐쇄)

- 7B 실행 = 모니터링 세션(hpca100 GPU2-3, user 협의로 슬롯 확보) / §⑧ 축분리 게이트 판정 = discussion 세션(fable).
- 악조건 7조건 평균 Δ(7B−H+) +0.28 < +0.5, 야간 4조건 −0.57 — H+의 야간 집중 이득이 연장되지 않음. clear_day +2.82 반등으로 H+의 −3.06은 프로브 노이즈로 재해석(조건별 밴드 ±1~3).
- 백본 승급 본설계 조건 미충족 최종 확정. 스케일링 5점 곡선 = 논문 그림 자산. 상세 [experiments/analysis/2026-08-09-probea2-backbone-scaling.md](../experiments/analysis/2026-08-09-probea2-backbone-scaling.md) §6.

## 2026-08-09 — ProbeA2 백본 스케일링 프로브 완료 (opus 세션)

plan.md #9 실행. 코드(`tools/probe_backbone_scaling.py`, develop `6b33a2b`/`2511b61`)는 labcode 위임 후
fresh-eyes 검수(실제 pretrained 로드·음성 가드 2종·selftest 독립 재현) + jarvis 실전 스모크(4/4 PASS) 통과 후 기동.

**결과**: frozen DINOv3 + 공용 경량 head, MUSES RGB, val mIoU(best) S+ 59.85 / B 62.82 / L 68.67 / **H+ 69.19**.
- G-A2-상한 Δ(H+−L)=+0.52 → 중간대역(사실상 포화 근접, S+→L +8.82 대비 급격한 수확체감)
- G-A2-하한 Δ(L−S+)=+8.82(>3.0) → "방법 기여는 대형 백본 전제"로 논문 스코프 정직 공개 필요, 용량 정합 방어 불가
- 조건별: H+가 야간·악천후(fog/rain/snow_night) +3.7~4.7 vs clear_day −3.06 — 헤드라인 상쇄됨. 오늘 밤 다른 발견(drop-lidar day 0.64 vs fog_night 7.19~7.39)과 같은 축.

원장 H12/H12′ 신설. 상세 = [experiments/analysis/2026-08-09-probea2-backbone-scaling.md](../experiments/analysis/2026-08-09-probea2-backbone-scaling.md).
미결: 7B 추가 측정(hpca100 A100 필요, 24GB OOM 위험) — 코디네이터 판단 대기.

## 2026-08-08 — current.md 스냅샷 전면 재작성 + .claude_logs 정리 (discussion 세션)

- **current.md를 진짜 스냅샷으로 복원**: 07-15~08-06 날짜 엔트리 22개가 스냅샷 블록에 적층돼 있던 것을 본 파일로 이관(아래 아카이브 절). 연구 정체성 문구를 반증된 RBMA attn-bias 중심에서 "학습 전용 손실 + per-modal LoRA 트렁크" 축으로 개정. DELIVER 최고 수치 3중 모순(68.19/67.74/69.44 동시 유통) 해소 — 현행 legal 최고 = P46 C3-only 본run @1024 평가 val 69.44/test 56.99.
- **MOC 전면 재등록**: 미등록 문서 40건(experiments 30·decisions 8·det 1·meta 1) 등록, 00_INDEX 갱신. 감사 및 적용 = 서브에이전트.
- **신규 제안 등록**: [decisions/2026-08-08-condexpert-adapter-probe-proposal.md](../decisions/2026-08-08-condexpert-adapter-probe-proposal.md) — 조건×클래스 어댑터(CEA) 방향, oracle 조건-전문가 상한 프로브 선행(게이트 G-P1/G-P2 사전 등록).
- 남은 화석 문서(이번에 배너만 부착): meta/taskboard.md(07-03 이후 방치), research/ral-paper-plan.md(07-15 이후 방치), plan.md GPU 예약표(07-18 시점).

### 🗄 구 current.md 스냅샷 블록 원문 (2026-07-15~2026-08-06 적층분, 2026-08-08 이관 — 아래 07-27~08-06 결과 엔트리들은 이 이관 전까지 본 history에 누락돼 있었음; 07-15~07-25 엔트리는 기존 엔트리와 중복될 수 있음)

**연구 정체성**: 기여는 **RBMA (Reliability-Biased Memory Attention)** — SAM2/SAM3 memory cross-attention **logit에 training-free reliability를 additive bias로 가산**. canonical 정리 = [research/novelty-and-related-work.md](../research/novelty-and-related-work.md).

**🎯 공식 목표 (2026-07-03 사용자 설정 — 모든 수치는 이 기준과 비교해 보고)**: ① **Seg = 논문 publish** — DELIVER(all-modal) **val ≥66.51 / test ≥56.71**, MUSES SOTA **val 79.72 / test 79.49**, MULTIAQUA도 실행 예정. ② **Det = 국가연구개발과제 R&D** — **mAP50 0.85** (v2 split 기준). 세션별 액션 할당 = [meta/taskboard.md](../meta/taskboard.md).

**챌린지 최선 (MULTIAQUA, 고정)**: **P9 ep131 & P22 ep120 공동 1위, M-score 82.10** (Val 93.3 / Test 70.9). P10~P27의 adaptive fusion은 모두 gate 상수수렴 병목으로 P9 미돌파 → 이 진단이 RBMA 동기.

**📝 2026-07-15 RA-L 논문 트랙 개시**: NAS 볼트 `_paper_submission/`에 ReliaDINO(=P34/P36 계보) RA-L 초안 v1 전 섹션 작성+컴파일 완료(9p, `ReliaDINO_RAL_latest.pdf`). 타 세션이 채울 실험 슬롯 8개 = [research/ral-paper-plan.md](../research/ral-paper-plan.md). ⚠️ legal 최선 = P34 val 68.19/test 56.62(test-SOTA −0.09, "57.60"은 test-best라 철회) → P34 재중심화 리라이트 예정.

**📝 2026-07-18 P38 MaskQueryLite hpca100 4×A100 본학습 중 (ETA 07-19)**: P36 공정 레시피(GATE·VETO·CALIB·ROUTER on / ATTN_BIAS·CONSISTENCY·PHYSAUG off / DGFUSION_AUG on) 동결 위에 Mask2Former-lite query head(100 query, 6-layer masked cross-attn, 공유 cls/mask-embed head, β-zero-init로 시작 시 P36 byte-identical) 추가한 1-변수 비교. mask-classification 구조로 전환해 `panoptic_inference()` 경로 확보 = MUSES **PQ** 산출이 처음으로 가능해짐(기존 per-pixel head는 구조적으로 PQ 불가 — DGFusion/CAFuser는 OneFormer 스택이라 PQ가 주표). 커밋 3bb2c41(develop 병합 tip 6d922bd). hpca100 GPU 0-3(A100×4)에서 07-18 launch(config `configs/hpca100-deliver_rgbdel_P38_m2f.yaml`, develop @c3d1184, EPOCHS 200, ~0.77s/it·497it/ep) — 기동 검증 통과(iter 342→420/497 전진, 4GPU 25GB/83-100%, 에러 0, M2F ENABLE 확인). 실데이터 2ep 스모크는 yeon GPU0에서 병행 진행 중(참고용). 상세 [models/arch-evolution.md](../models/arch-evolution.md) P38 / 실행 현황 [experiments/plan.md](../experiments/plan.md). 판정 게이트 = P36 fair(val 67.74/test 55.62) 대비 + thin-class(Wall/Water/RailTrack) IoU. 🔴 **bengio seg-P37a/b는 사망 확정**(GPU5 HW 고장, 재부팅 후 SSH 미복귀) — jarvis 재기동분이 계보 승계.

**📝 2026-07-20 P39 Dual-Path Compete 구현 완료 (학습 대기)**: P38(MaskQueryLite) 게이트 미달을 이어받아, P30~P38 계보의 반복 실패 패턴(zero-init 잔차 사장·router 유일 실적·FUSED rank 병목·클래스축/도메인축 위치 불일치·event 기여의 데이터셋 종속성)을 실패-키로 역변환해 설계에 내장(근거 [decisions/2026-07-20-p39-dual-path-compete-proposal.md](../decisions/2026-07-20-p39-dual-path-compete-proposal.md)). 구조 = **V1 트렁크 rank 확장**(모달별 선형 투영 가산 합류, zero-init 아님) + **V2 modal-token query attention**(융합 병목 우회, det 폴백 유지) + **V3 anchored+free query**(K 클래스 고정 + 자유 Hungarian) + **V4 balanced point sampling**(클래스당 쿼터 256) + **V5 per-class Λ 중재 + path dropout 경쟁(dense-only 25% / query-only 25% / 결합 50%) + router 직접 CE(0.4)** — β 잔차 결선은 폐기. 전 항목 토글 가능(`p39_query_off`/`p39_trunkexp_off` 등 + config off). **단일 아키텍처로 DELIVER·MUSES 모두 커버**(user 지정). 합성 스모크 **PASS**(5지점 grad, 토글 유효, det 폴백, P38 호환 등가성 확인) — 실데이터 스모크는 미실행(yeon 배치 예정, 본학습 선행조건). config 3벌: `configs/hpca100-deliver_rgbdel_P39_dpc.yaml`(200ep)/`configs/jarvis-muses_rgbel_P39_dpc.yaml`/`configs/yeon-deliver_rgbdel_P39_dpc_smoke.yaml`(2ep). **판정 게이트(사전 등록)** = DELIVER: P36 fair(val 67.74/test 55.62) + thin-class 복원(Wall≥13/Water≥9.5/RailTrack≥62) · MUSES: P38 val 82.22 이상. 배치 = 대기열 1순위([experiments/plan.md](../experiments/plan.md)) — hpca100(P38-DELIVER 종료·판정 후 그 슬롯) / jarvis(P38-MUSES 완주 후). 상세 [models/arch-evolution.md](../models/arch-evolution.md) P39. 커밋 c31dcd5(develop).

**📝 2026-07-20 P39 학습 진행 + 분석 판정 (analysis 세션)**: 두 벤치 모두 학습 중이며 **모듈 기제는 성공, 성능 전환은 실패** 상태.
- **모듈(조기 즉검, [analysis/2026-07-20-p39-earlycheck-toggles.md](../experiments/analysis/2026-07-20-p39-earlycheck-toggles.md))**: V1 rank확장 off-Δ **+0.76~2.89(전 조건·양 벤치 최대 기여)**, V5 query경쟁 MUSES 전 조건 +(최대 +1.09), router 의존 **+22~40 → +0.4~2.3으로 해소**(직접감독 성공), arb λ 0.69→1.0~2.3 성장. **5세대 만의 첫 non-no-op** — 실패-키 처방(키1 경쟁결합·키2 직접감독·키3 rank확장)이 기제 수준에서 전부 유효.
- **DELIVER 4모달(img/depth/event/lidar) 3시점([analysis/2026-07-20-p39-deliver-3ckpt-compare.md](../experiments/analysis/2026-07-20-p39-deliver-3ckpt-compare.md))**: val **65.68@ep64로 P38 피크(65.19) 첫 돌파**했으나 **test 5-cond 평균은 최저 50.98**(ep60 51.96 > ep38 51.65 > ep64) — **val↔test 순위 역전**. 손실의 대부분이 **RailTrack 단독 −20.4**(cloud 59.2→6.4, 전 조건 진행형). 원인 = query·router가 동일 클래스를 상충 점유(ep38 night: query_off RailTrack −25.4, router_off −24.4) + gate/calib이 thin-class에 **유해**(ep60 night off 시 +35.9/+26.0 — 3세대 no-op에서 유해로 판정 변경). thin-class 게이트 **세 시점 모두 0/3 미달**.
- **MUSES 3모달(img/lidar/event) 공식 test**: P39-DPC ep146 = **78.881**(P38-m2f 79.025 −0.144, P34-3modal 78.979 −0.098) → 미돌파. 단 **주야 격차 5.14→3.73(−1.41)**로 개선, clear_night +3.69인데 **fog_night 62.68로 −12.05 붕괴**(전 제출 최저)가 전체를 상쇄. fog_night 정밀 대조분석(P39 ep146 vs P38 ep156, 조합 CASE 지원 커밋 dee524f) 진행 중.
- **🔴 physaug는 공정성 문제로 사용 배제(user 판정 07-20)** — P39.1 변수에서 제외하고 게이트는 아키텍처만으로 넘는다. 헤드라인 비교표는 physaug-off 계열(P35/P36 fair·P38·P39)로만 구성.
- **P39.1 후보(physaug 제외)**: D-1 V5 Λ 배타/온도 선택(query·router 상충 해소) · D-3 gate/calib 완전 off(유해 판정) · D-2 앵커 query 클래스 균형 손실 가중 · MUSES는 전 모달 동시 열화 시 V2 modal-src fallback.
- 모듈·제안영역 시각 리포트(fig 8장+판정표) = NAS `analysis_logs/module_report_20260720/`, 포인터 [analysis/2026-07-20-module-visual-report.md](../experiments/analysis/2026-07-20-module-visual-report.md). 실패-키 canonical = [analysis/2026-07-20-failure-keys-p38-deliver-p37a-muses.md](../experiments/analysis/2026-07-20-failure-keys-p38-deliver-p37a-muses.md).

**📝 2026-07-21 P39.1(rank 수리) + P40(RCA) 구현 완료 (학습 대기)**: P39-MUSES 표준분석(lidar effective-rank 4.7 붕괴, adapter가 압축 주체)과 fog_night 붕괴(62.68) 원인규명을 관련연구 딥리서치 3편(rank collapse / modality imbalance / fog 물리)과 교차검증해 제안·구현. 근거 = [decisions/2026-07-21-p39_1-p40-rank-rca-proposal.md](../decisions/2026-07-21-p39_1-p40-rank-rca-proposal.md). 커밋 **ac5c7fe**(develop).
- **P39.1** = P39-DPC 위에 V1 트렁크 결합을 `fused += tanh(γ)·MLP_m(f_m)`(LN→1×1→GELU→1×1, γ init 0.1 — 0이면 gradient 완전 차단이라 절충)로 교체(R-1) + per-modal 토큰 VICReg var+cov(R-2, lidar×1.0/기타×0.25, λ 0.1/0.01, 2048 서브샘플) + M-2(gate/calib/veto config off, fog_night 유해 실증 반영) + eval마다 per-modal effective-rank 로그(`p391/rank_*`) 추가.
- **P40** = P39.1 위에 RCA(Reliability-Conditioned Attenuation) — C-1 lidar 리턴 유효성 신호(입력 유도) 가드/분석 + C-2 자기추정 rel(img) 배치 하위 분위(30%) 샘플 img feature soft 감쇠(α 0.1~0.5, hard-zero 금지, p_max 0.5, warmup 20ep, 학습 전용) + C-3 감쇠 샘플 한정 lidar readout 보조 CE(w 0.5, gradient 출구).
- config 5벌: `jarvis-muses_rgbel_{P39_1_rank,P40_rca}.yaml` / `hpca100-deliver_rgbdel_{P39_1_rank,P40_rca}.yaml` / `yeon-deliver_rgbdel_P40_rca_smoke.yaml`(아키 동일 = 단일 모델 제약 유지).
- 합성 스모크 **PASS**(RCA pick 발생, C-1 가드 동작, 손실 유한, grad 흐름, eval 결정론, linear 모드 하위호환).
- **판정 게이트(사전 등록)**: P39.1 ep30 = lidar effective-rank ≥15 & fog_night drop-lidar ≥4.0(미달 시 R-3: r16+rsLoRA로 재기동) · P40 = MUSES test ≥79.025 & fog_night ≥74, DELIVER = P36 fair + thin-class.
- **실행 순서**: 분석 선행 2건(fog val per-scene 감사 + P39 ckpt trunk_exp-off rank 재측정 — **분석 세션 몫, 학습 0**) → P39.1 투입(첫 빈 슬롯) → rank 게이트 통과 후 P40 투입. 대기열 [experiments/plan.md](../experiments/plan.md) #1(P39.1)/#2(P40). 상세 [models/arch-evolution.md](../models/arch-evolution.md) P39.1/P40.

**📝 2026-07-24 P43~P45 CVPR SOTA 제안 등재 (딥리서치 6축, 학습 대기)**: 멀티에이전트 딥리서치(모달불균형·상호증류·fog·panoptic·condition-adaptive·SOTA지형 6기 병렬) 교차 종합으로 3안 등재 — [decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md](../decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md). **전략 판정(Codabench 실측)**: MUSES mIoU 1위 = 미발표 카메라단독 GtA 82.39, 2위 = frozen-SAM 2모달 81.07 → **mIoU는 융합에 죽은 SOTA 축**; **PQ 1위 DGFusion 61.03은 사정권 + frozen-VFM 참가자 0 = 유일한 현실적 SOTA 축**(우리는 현재 PQ 산출 불가 = 구조적 배제 상태). ① **P43 PanopticDual(헤드라인)** = dual-head 공동학습(per-pixel 유지 + M2F Hungarian 독립 주손실, PMT 2603.25398 레시피 + multi-depth lateral) → PQ 확보, 착륙 지대 58~61, ep30 게이트 = PQ_thing>0 & thin-class −1pt 이내. ② **P44 BMR** = MMPareto gradient 통합 + peer 상호증류 + MCRM 국소 마스킹(전부 loss/gradient 레벨, P42 후계) → fog +2~5pt, ep30 게이트 = dMIoU(lidar)>1. ③ **P45 FogStyle** = FIFO식 fused-feature 스타일 불변(P44 위 토글). 대기열 #10/#11 등재. 선행(학습0) = P38 ckpt 기존 m2f_head로 val PQ 하한 실측.

**📝 2026-07-25 P43/P44/P45 구현 완료 + develop 병합 (학습 대기, hpca100 첫 슬롯)**: P43 PanopticDual + P44 BMR + P45 FogStyle 구현 완료, develop 병합 35ddbe0(+config 3e3b54f). 제안 문서 = [decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md](../decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md)(§7 토론 반영 포함). P43 = `semseg/models/reliadino/panoptic_head.py`(MaskClsHead, 100 query, Hungarian CE/BCE/Dice + PointRend, semantic mask-cls 모드) + encoder.py multi-depth lateral(blocks 5/11/17) + model.py 배선(`_encode_all`/`_apply_p43_lateral`/`panoptic_inference`/`semantic_from_queries`), 독립 주손실 `L = L_pixel + λ(t)·L_mask`(λ 0.1→1.0 warmup 5ep), configs {jarvis-muses,hpca100-muses,hpca100-deliver,yeon-deliver-smoke}_P43_pdual. 합성 스모크(`tools/smoke_p43.py`) 전건 PASS(독립성 assert 포함, off 시 baseline byte-identical). PQ 실측은 MUSES panoptic GT 부재로 TODO. P44 = `semseg/models/reliadino/mmpareto.py`(B-1 gradient 통합) + `p44.py`(B-2 mutual KL/relational correspondence, B-3 coverage-pattern 국소 마스킹, V-1 presence 재정규화, P45 fogstyle) + fusion.py/model.py/train_reliadino.py 배선, configs {jarvis-muses,hpca100-deliver}_P44_bmr + yeon smoke. 스모크(`tools/smoke_p44.py`) 86 assert PASS. 구현 기록 = [models/p44-bmr-implementation.md](../models/p44-bmr-implementation.md). 병합 후 P43+P44+P45 동시-on 통합 검증(forward/backward 유한·eval 결정론·panoptic_inference 동작) PASS. 학습0 검증 2건(`tools/analyze_router_coverage.py`, develop 7b053e0)이 hpca100 GPU2/3에서 실행 중 — 결과는 별도 세션이 회수 예정. 배치: P43-MUSES가 hpca100 GPU2,3 첫 슬롯([experiments/plan.md](../experiments/plan.md) ⚡ 절 기재).

**📝 2026-07-27 MUSES 공식 test 신기록 — P39.1-seed2 79.788**: `muses_P39_1_seed2_3modal_ep208_submission.zip`(val-best 82.62@ep208) 공식 test mIoU **79.788** — 구 최고 P38-m2f 79.025 대비 **+0.763, 새 MUSES test-best**로 대체. SOTA(GtA 82.39) 격차 **−3.37 → −2.60**로 축소. val→test 낙차 −2.83(82.62→79.79). per-condition: clear 79.300/fog 78.705/rain 79.063/snow 79.042, day 80.246/night 76.818(격차 −3.43), fog_night **69.610(전 조합 최악)**, snow_day 71.155<snow_night 77.413(**역전 3회째**). 약클래스(full): motorcycle 58.07·rider 59.47·pole 62.07·fence 65.70. 상세 [experiments/log.md](../experiments/log.md) §2026-07-27, 제출 인덱스 `/ailab_mat2/personal/jemo_maeng/src/Project/Drone/drone-memorysam/submission/muses/MUSES_TEST_RESULTS_INDEX.md`.

**📝 2026-07-27 P43-PanopticDual MUSES 표준분석 완료**: adapter·lidar eff-rank(23.5~28.0, VICReg OFF에도 건강, P39-DPC rank붕괴는 트렁크 자초로 P43 회피)·LATERAL(Δ +0.3~+1.9, feat_cos~0.75 no-op 아님)·router(Δ +4.7~+11.3) 정상 작동, 융합병목(per-modal 25~35 → FUSED_pf 5.5~11.3 급압축)만 잔존. **4모달 실증 근거**: drop-lidar dMIoU day/clear 0.64 → night 2.26·snow_night 2.73·rain_night 4.99·**fog_night 7.19**(비RGB의 adverse-night 인과 기여 확인, P39.1-DELIVER −0.78과 정반대) vs drop-event≈0~음수(잉여/사망, CKA(event~lidar) 0.79~0.85) → 4번째 모달은 event 대체가 아니라 **radar 추가**가 유력(radar-fix 재실험 최우선). 상세 [experiments/analysis/2026-07-27-p43-pdual-muses-standard-analysis.md](../experiments/analysis/2026-07-27-p43-pdual-muses-standard-analysis.md).

**📝 2026-07-27 P39.1-seed2(우리 최고, val 82.62/test 79.788) MUSES 표준분석 완료**: VICReg(R-2)가 lidar eff-rank를 78.5~100.3까지 확장(P43 VICReg-off 23.5~28.0의 3~4배) 실증, trunk(R-1, p39_trunkexp_off) 전조건 +2.05~+6.78 순기여, router +0.5~+4.5 순기여, drop-lidar 야간·adverse(fog_night 7.39/snow_night 7.6/rain_night 7.57) 인과 기여 확인 — P39.1의 R-1·R-2 기제 모두 검증됨. 흠: arbiter query가 일부 야간 조건(rain −0.26/night −0.37/clear_night −0.29)에서 미세 유해. 4-modal(+radar) 착수 근거로 연결(drop-lidar 야간 기여 → radar가 fog에서 lidar 산란 보완 기대). 상세 [experiments/analysis/2026-07-27-seed2-p39_1-muses-standard-analysis.md](../experiments/analysis/2026-07-27-seed2-p39_1-muses-standard-analysis.md).

**📝 2026-07-28 P44-BMR MUSES — hpca100 외부 preempt 사망 → 재개 성공**: hpca100 외부 preempt 사망(07-28, best val 80.59@ep126 미완주) → **hpca100 preempt 후 재개 성공(07-28, ep150부터, HF offline fix)**. BMR 기제는 DELIVER P44-BMR(jarvis 진행중)로 계속 검증.

**📝 2026-07-28 P39.1-rank 5-seed variance 완결**: seed3 완주(81.89@ep204, Total 20:47:50)로 5-seed 전원 완주 — seed1 82.03/seed2 82.62/seed3 81.89/seed4 81.92/seed5 81.70(범위 81.70~82.62, 평균 82.03, 논문 variance 보고용).

**📝 2026-07-28 P44-BMR MUSES 표준분석 완료**: val 80.71@ep156 완주분 표준분석 결과 — **BMR이 비RGB(lidar) 사용을 P39.1/seed2 대비 늘리지 못함**(drop-lidar day −0.42, seed2의 day 4.24보다 낮음). val 이득도 없음(80.71 < seed2 82.62, −1.91). 유일한 특징은 lidar 사용의 야간 편중(fog_night 6.71 vs day −0.42) — test(adverse-night 비중 높음) 전이 여부는 남아있음. DELIVER에서도 P44-BMR(66.31)이 P39.1-rank(67.60) 대비 우위 없음(정체 지속). 상세 [experiments/analysis/2026-07-28-p44-bmr-muses-standard-analysis.md](../experiments/analysis/2026-07-28-p44-bmr-muses-standard-analysis.md).

**📝 2026-07-28 P44-BMR MUSES 공식 test — 78.429, BMR 방향 종료**: `muses_P44_bmr_3modal_ep156_submission.zip` 제출 결과 **공식 test 78.429** — seed2(79.788) 대비 **−1.36**, P38(79.025)·P34(78.979)보다도 낮음. SOTA(82.39) 격차 −3.96. 🔴 **fog_night 56.443 = seed2(69.61) 대비 −13.2pt 파국** — "야간편중 lidar 사용이 유리"라는 BMR 가설이 test에서 완전 반증(오히려 야간·fog에서 seed2보다 나쁨). snow_day(68.60)<snow_night(72.07) 역전 재현. **BMR 방향 종료(val·test 모두 P39.1 열세)** — 우리 test 최고는 seed2 79.788 그대로. 상세 [experiments/log.md](../experiments/log.md) §2026-07-28.

**📝 2026-07-28 P43-PanopticDual MUSES 공식 test — 79.351(우리 2위)**: `muses_P43_pdual_3modal_ep156_submission.zip`(val 82.51) 제출 결과 **공식 test 79.351** — seed2(79.788) 대비 −0.44로 **2위**, 단 P38(79.025)·P34(78.979)·P44(78.429)보다는 높음. SOTA(82.39) 격차 −3.04. day 80.81(seed2 80.25보다 우세)·night 75.19(seed2 76.82보다 열세)·fog_night 67.76(seed2 69.61보다 열세) — PQ 헤드 병행학습이라는 다른 기제인데도 P39.1 계열 수준의 성능, MUSES 최고는 여전히 **seed2 79.788**. 상세 [experiments/log.md](../experiments/log.md) §2026-07-28.

**📝 2026-07-30 P46-CTR DELIVER — RailTrack 게이트 통과(C1+C3 ep40, class-transfer 가설 확증)**: c1c3(C1_RCS+C3_PROTO, C2_MCC off) ep40 체크포인트(val 67.36)의 test@768 per-class eval에서 **RailTrack test 4.02(base)→59.10(+55.1)** — 사전등록 primary falsifiable 게이트(≥40) 압도적 통과, DGFusion(64.47)에 근접. Wall/Water/Bridge는 게이트 제외(DGFusion도 test IoU 0~4로 동반붕괴 확인됨, §9) 그대로 저조(10.84/10.96/0.02). Overall test는 52.47→54.92(+2.45)로 개선되었으나 secondary gate(56.62)·DGFusion(56.71) 미달 — **RailTrack 회복이 overall 돌파로 직결되진 않음**(다른 붕괴 클래스가 천장). val에서는 RailTrack 18.53으로 test보다 낮은 역전 현상 관찰(해석 보류). ep40은 중간 체크포인트(학습은 계속 진행 중, ep200 완주 후 재판정 예정) — C1 RCS의 단독 기여를 분리하는 C3-only ablation(jarvis GPU4-7)도 병행 중이며 ep40 도달 시 동일 gate eval 예정. 상세 [experiments/analysis/2026-07-30-p46-ctr-c1c3-railtrack-gate.md](../experiments/analysis/2026-07-30-p46-ctr-c1c3-railtrack-gate.md).

**📝 2026-08-06 P46-CTR C3-only 완주 — fair-eval 최종(SOTA 미돌파, DGFusion 상회 유지)**: C1 유해 판정 이후 C3-only 단독(본+seed2)이 완주, val-best ckpt만으로 fair-eval 확정 — **legal 최고 = 본(original) val-best@ep70, @1024 평가 val 69.44 / test 56.99**(RailTrack 67.69, base 4.02 대비 압도적 회복). **현행 DELIVER SOTA(MM SAM-adapter val 69.60/test 57.35) 대비 val -0.16/test -0.36 미돌파**, 단 **구 DGFusion 기준(66.51/56.71)은 val·test 동시 상회(+2.93/+0.28)로 no-tradeoff 우위** 유지. seed2 재현성 확인(같은 방향, test -0.59 단일런 편차). 이전 ep40 중간ckpt의 "test-SOTA 예비 도달" 판정은 **철회**. 상세 [experiments/analysis/2026-08-06-p46-c3only-fair-eval-final.md](../experiments/analysis/2026-08-06-p46-c3only-fair-eval-final.md).

**🏆→⚠️ 2026-08-03 P46 C3-only λ0.2 DELIVER 완주 — SOTA 미달(정정 2026-08-04)**: jarvis GPU4-7, 200/200 완주(Total 07:58:28). 원 보고 "test 57.05@ep108 = DELIVER test SOTA 돌파"는 **오보로 철회** — 57.05는 test-best 체크포인트 값으로 규약(val-best 또는 final-iter만 legal)상 무효. **legal 재계산: val-best test 54.60@ep118 / final-iter(ep200) test 55.69**, val 67.47@ep118. λ 스윕(0.05/0.1/0.15/0.2/0.3) 중 legal 최고는 λ0.05(55.62 val-best/55.69 final-iter) ≈ λ0.2와 평탄, λ0.3에서 악화(54.52/55.04) — **legal 최고 test ≈ 55.7, DGFusion SOTA 56.71 대비 −1.0(미달)**. 단 base(P39.1-rank) 대비 P46-3의 실제 이득은 견고: test **+1.35(val-best)/+1.74(final-iter)**, val **+0.97**. val은 λ0.05가 최고(68.57) — **val·test가 서로 다른 λ를 선호**. 미해결: RailTrack val<test 역전, DGFusion final-iter 프로토콜 차이. 상세 [experiments/analysis/2026-08-03-p46-c3only-lambda-sweep.md](../experiments/analysis/2026-08-03-p46-c3only-lambda-sweep.md).

**📝 2026-08-04 MUSES 4모달 seed2(P39.1-rank ep260) 공식 test 수신 — 79.571, radar 무익 재확정**: `muses_P39_1_rank_4modal_seed2_ep260_submission.zip`(val 82.35) Codabench 공식 test **79.571** — 3모달 seed2(79.788) 대비 **−0.217**. drop-radar ablation(dMIoU +0.13)·3-seed race 실패(전원 82.62 미돌파)에 이어 공식 test에서도 radar가 이득 없음이 재확인됨. 조건별 clear 78.926/fog 78.432/rain 78.671/snow 78.537(spread 0.49), day 80.435/night 76.442(gap 3.99), fog_night 64.238(전 조합 최악). 상세 [experiments/registry.md](../experiments/registry.md) `hpca100_muses_rgbelr_P39_1_rank_4modal_seed2` 행, 조건별/per-class 전체 `/ailab_mat2/personal/jemo_maeng/src/Project/Drone/drone-memorysam/submission/muses/MUSES_TEST_RESULTS_INDEX.md` 제출 8.

**🛠 2026-08-04 P47-2 UniBal(Uni-modal Balance, 구 D-2) 구현 완료 — 학습 대기**: 제안 [decisions/2026-08-03-p47-mub-muses-proposal.md](../decisions/2026-08-03-p47-mub-muses-proposal.md) §3 D-2의 코드화. Base = **P39.1-rank MUSES 4모달 seed2 동결**(val 82.35). 각 모달 encoder(frozen ViT+LoRA) 출력에 **모달별 독립** 경량 head(GroupNorm→1×1)를 달고 동일 GT CE를 주손실에 직접 합산(키1) — 진단은 modality laziness(리더보드 모달↑=순위↓, 우리 4모달 82.35 < 3모달 82.62; P46-C3 손해가 clear/day 집중 = RGB 본류 병목). 신규 `semseg/models/reliadino/p47.py` + `tools/smoke_p47.py` + `configs/hpca100-muses_rgbelr_P47_2_unibal_4modal.yaml`. **추론 불변**(eval |Δ|max=0)·**추가 forward 없음**(feats 재사용)·**DELIVER 무영향**(P47_2 키 부재 시 완전 동일, 해당 P46 C3-only λ0.2 run 경로 무변경 — 그 run의 legal 최고 test는 55.7, 정정 2026-08-04: 57.05는 test-best로 무효). 메모리 실측 +51.7 MiB/스텝(BS1·4모달·1024²·bf16). 스모크 `--ddp` 포함 전항목 PASS, **실데이터 미기동**. ⚠️ 구현 중 확인: base에 이미 per-modal aux CE(`FUSION.AUX_CE_WEIGHT`)가 있어 P47-2는 그것과 **head 목적 분리 + 모달별 가중 + OGM-GE 결선**으로 차별화했다 — 이 판단의 1차 확인점이 **ep30 즉검(`[P47-2] per-modal acc`의 모달별 분화)**이다. 선택 토글 OGM-GE(2203.15332)는 구현·검증했으나 기본 off. **D-1(투영 밀도화)은 미포함**(단독 변수). 다음 = fresh-eyes 검수 → develop 병합 → A100급 4장 확보 시 기동. 상세 [models/arch-evolution.md](../models/arch-evolution.md) §P47-2.

**🛠 2026-08-04 PQ 평가 경로 배선 완료 — 이제 우리 최고 계보(M2F)에서 PQ 산출 가능, 남은 블로커는 GT 다운로드뿐**: 지금까지 `model.panoptic_inference()`는 **`self.p43`으로만 라우팅**돼, P43 off / `MODEL.M2F.ENABLE: true`인 실전 P39.1-rank 계보는 **PQ를 낼 수 없었다**. 활성 헤드 분기(p43 → 기존 경로 무변경 / m2f → `MaskQueryLiteHead.panoptic_inference` / 둘 다 없으면 RuntimeError)를 넣고, MUSES **레터박스 역변환**(마스크 **로짓** 단계에서 stride4→1024²→pad crop→native 1080×1920, 그 다음 sigmoid/argmax — 이진화 후 리샘플 금지)과 **AUPQ 포맷 writer**(COCO-panoptic json + `rgb2id` PNG + Cityscapes **labelIds**)를 붙였다. 신규 `tools/eval_pq.py`·`tools/pq_format.py`·`tools/smoke_pq.py`(73 check PASS, 공식 AUPQ 스크립트와 수치 일치 실측). **재학습 불필요**(기존 ckpt query 사용), semantic 추론 `|Δ|max=0`, P43 경로 무변경(`tools/smoke_p43.py` 전건 PASS). 🔴 **남은 블로커는 코드가 아니라 데이터** — MUSES `gt_panoptic`/`gt_uncertainty` 미다운로드([experiments/plan.md](../experiments/plan.md) #4)라 실측 PQ는 GT 확보 후. test는 GT 비공개라 도구가 `--split test`를 거부한다. 상세 [status/history-2026H2.md](history-2026H2.md) 2026-08-04.

**⚠️ 2026-08-05 P46 C3-only λ0.2 seed2 DELIVER 완주 — 재현성 검증도 실패**: jarvis GPU1,2,3, 200/200 완주(04:43, Total 18:09:40). **val-best test 55.55@ep62**(val 67.74) / **final-iter(ep200) test 55.31**(val 65.71) — legal 두 프로토콜 모두 **내부최고 DELIVER test 56.62(P34/P36 fair)에 미달**(val-best −1.07, final-iter −1.31). best test 56.30@ep146은 **test-peeking이라 사용 불가**(참고 기록만). 원본 lam02 런(legal val-best 54.60/final-iter 55.69, 08-03 정정 참조)과 같은 미달 대역으로 재현 — **λ0.2 SOTA 돌파는 재현성 검증에서 최종 반증**. 추가 관찰: val이 ep62 67.74 → ep200 65.71로 **−2.03 하락**(138 epoch 추가 학습이 오히려 val 악화) → **λ0.2에 EPOCHS200은 과함**, 후속 λ 실험은 EPOCHS 재검토 필요. **DELIVER 현재 최고는 여전히 P34/P36 fair val 67.74/test 56.62 — 변동 없음.** 상세 [experiments/registry.md](../experiments/registry.md) `jarvis_deliver_rgbdel_P46_ctr_c3only_lam02_seed2` 행.

**⚡ 2026-07-08 최신 (아래 표는 07-02 시점, P30~P31 시대의 기록임)**

| 트랙 | 상태 | 수치 / 다음 액션 |
|------|------|------------------|
| **P32 (CoRB) seg** | 🏁 **학습 완료 + 4축 독립 검증 완료** | 최종 **Day-Val 64.12@ep98(계보 최고) / Test 55.00**(P31 54.85 +0.15, P28 55.27에 −0.27 미달; 목표 갭 val −2.39/test −1.71). 검증 결론: CoRB attn-bias는 **유의한 순손해**(ΔmIoU −0.013, p=4.5e-22) — 신호는 유효, pre-softmax 주입은 무효. 지배 원인 = per-class 전이 붕괴(복구 상한 +7.9pt). 상세 [experiments/analysis/p32-verification-p33v2.md](../experiments/analysis/p32-verification-p33v2.md) + 볼트 `research/vault/P32_CoRB/P32_정량검증_실패분석_20260708.md` |
| **P33-v2 (CG-MoD 개정)** | ✅ **설계 완료 (구현 대기)** | 원안(doc 26) 적대적 비판 + 딥리서치 3축 반영: M0 무학습 진단 3종 → M1 class-transfer 복구(RCS+text-anchor+MIC consistency, night+**sun**) → M2 dropout+distillation → M3 soft gate(corr_veto) → M4 CoRB 제거. 기대 test 56.5~58. Global escape: val<65.5 → 카드 A(DINOv3-RBMA) 전환. 볼트 `research/vault/P33_CGMoD/P33_v2_설계개정_20260708.md` |
| **Det (국책과제)** | 🎯 **목표 달성** | egofill 데이터(2.01×)만으로 **mAP50 0.8501**@ep9 (official v2 test). 남은 서사 = 저조도 robustness delta. 상세 doc 19 E2.5 |
| **옵시디언↔repo 동기화** | ✅ 규약 제정 | NAS 볼트 canonical, `scripts/sync_research_vault.sh`(NAS→repo pull), 실험폴더 패턴 `P<N>_<이름>/`. `research/vault/README.md` §🔄 |

**⚡ 2026-07-15 15:50 갱신 — seg 현재 트랙 (최신). B200 학습 전부 완주, 도는 프로세스 0.**

> 🔴 **보고 기준 정정(07-15)**: 트레이너는 `epochNN_<val>_topK`(val-best)와 `test_epochNN_<test>_topK`(**test-best**) 두 계열을 저장한다. **test-best 인용 = test셋 훔쳐보기라 논문 불가.** 소유자가 P35 config에 이미 명시: *"ckpt 선정: val-best만 보고(합법)"*. 07-12~14의 "P34 test-SOTA 57.60 돌파" 등 보고는 **전부 test-best 기반이라 철회**. 아래는 **legal(val-best) 실측**.

| 모델 | val-best | 그 에폭 test | vs val-SOTA 68.6 | vs test-SOTA 56.71 | 목표(66.51/56.71) |
|---|---|---|---|---|---|
| **P34 ReliaDINO (최선)** | **68.19** @ep120 | **56.62** | **−0.41** | **−0.09** | val ✅ / test ✗ |
| P35 paper | 67.61 @ep78 | 55.52 | −0.99 | −1.19 | val ✅ / test ✗ |
| P36 router | 67.74 @ep52 | 55.62 | −0.86 | −1.09 | val ✅ / test ✗ |

> 🔴 **어떤 모델도 test-SOTA 미돌파.** 최선 = **P34: val 68.19 / test 56.62 (test −0.09로 아깝게 미달)**.

**모델 구성(config diff 실측)**: `P35 = P34 − ATTN_BIAS(RBMA) − CONSISTENCY − PhysAug`(DGFusion 공정 레시피) · `P36 = P35 + Per-Class Reliability-Anchored Router`(P31 포트).
- **P34 vs P36 직접 비교는 부당**(P34만 PhysAug on). **정당한 짝 = P35 vs P36 → 라우터 val +0.13 / test +0.10 근소 우위**(노이즈 수준). 지난 "라우터 이식 실패" 판정 철회.
- **노벨티**: 새 메커니즘은 **P36 > P34**(router는 P36만 보유). P34가 더 가진 ATTN_BIAS·CONSISTENCY는 소유자 G0c ablation에서 **효과 ≈0**(baseline 68.20/56.64 vs strip-full 68.45/56.38; **gate/calib만 test +0.26 실기여**). → **간판 노벨티 RBMA attn-bias가 DINOv3 계보에선 무력**, P34 수치 우위는 대체로 PhysAug(증강) 덕. 논문 서사 재정비 필요.

| 트랙 | 상태 | 비고 |
|---|---|---|
| **P36_router** | 🏁 **완주**(ep200/200, 07-15 11:14 KST) | best ep52/58 이후 148/142ep 미갱신, val 끝까지 61.45 열화. per-class 붕괴: Bridge 0.06·Other 4.35·Ground 4.83·Wall 5.67·Dynamic 6.31·Water 10.10 (주력 Road/Sky/Cars/Bus/Truck은 90+ 정상). ckpt 백업 완료. |
| **MUSES × P34-ReliaDINO** | 🏁 **완주 + 공식 재평가 완료** | **공식 val mIoU 80.86**@ep276(내부 81.02 −0.16, thin class 집중). 프로토콜=CAFuser `MUSESSemSegEvaluator`(=stock detectron2, argmax 전 native 업샘플·GT 무리사이즈) 소스 확정. **DAY 83.56 / NIGHT 82.03(−1.53만) — 악조건 robustness 강함**(공통 11클래스 통제; naive는 조건별 클래스수 상이로 오해 유발). 🔴 **SOTA 주장 불가**: **79.72=DGFusion val(CAFuser 아님; CAFuser 78.71/CAA 79.04)**, **MUSES는 test로 랭킹**(DGFusion test 79.49)인데 우리는 test 없음 + 백본 10×(ViT-L 300M vs Swin-T 28M) + val-selected ckpt. **결론 = Codabench 14005 test 제출**(hinton 가능, 계정 필요); *방법* 주장하려면 Swin-T 동급 재학습. 회수 `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/ckpts/MUSES_P34_20260715/`(ckpt 1.7G + official_eval/ raw confusion 포함). loader+config develop 병합(b4d69c1). |
| **🔴 B200 마감** | **2026-07-15 23:59 KST** (잔여 ~8h) | 학습 전부 완주·회수 완료. 백업: `B200_backup_20260715/`(8.7G) + `P34_final_20260713/` + `MUSES_P34_20260715/`(1.7G). 구세대 가중치 ~400GB는 의도적 미백업(로그·config만). |

**진행 중 트랙 (2026-07-02 시점 기록 — 위 표가 최신)**

| 트랙 | 상태 | 최신 수치 / 다음 액션 |
|------|------|----------------------|
| **seg: P34 ReliaDINO (B200 DELIVER)** | 🏁🏆 **완주**(07-13 15:34, DINOv3 ViT-L/16 frozen+RBMA) — 최종 **Val 68.19@ep120 / Test 57.60@ep140**. **Test-SOTA(DGFusion 56.71) +0.89 돌파**(경쟁 지표 승리, 계보 최초) / Val 목표 66.51 달성(val-SOTA 68.6엔 −0.41). **P34=확정 최선 seg.** best ckpt NAS 회수·검증 완료(/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/ckpts/P34_final_20260713). 모니터 RUN-20. |
| **SAM2 RBMA seg (P29, B200)** | ⏹ **종료**(ep150, 2026-06-30 11:03; P30 띄우려 수동 중단) | 최종 best **Val 63.20@ep100 / Test 54.34@ep146**(ckpt 보존). val 70 미달·ep34부터 60~63 정체. 모니터 RUN-2 |
| **SAM2 RBMA seg (P28, B200)** | 🔴 사망(ep16, 2026-06-24) → **P29로 대체됨** | best Val 57.87@ep12 / Test 50.61@ep12. `last_checkpoint.pth` 보존. 모니터 RUN-1 |
| **Det 객체검출** | 🎯 **best=bengio det_P29_egofill mAP50 0.8501** / event ablation 완주·final_full 진행 | **egofill(RUN-11) 🏁완주**: best **mAP50 0.8501@ep9**(공식 v2 test) — **목표 0.85 달성**(lidar egofill+2×데이터). **det_P29_event(RUN-14) 🏁완주**(07-07): best mAP50 **0.8427**@ep14 → event≈egofill-lidar(−0.008, 모달 ablation 유의미). **det_P29_final_full(RUN-15) 🟢학습중**(07-08~): P29+egofill을 최종 annotation(_final_ann/instances_train_egofill.json)으로 재학습, EPOCHS50 ep0. det_P31_v3clip(RUN-10) 완료: mAP50 0.4724(v3clip=비공식). P30-Det 0.256. 모니터 RUN-10/11/14/15 |
| **SAM3 RBMA (포팅)** | **학습/디버깅 중** (DELIVER 25cls) | ✅6/21 decoder repurpose로 class-collapse 돌파: val 8.49→**16.27@ep22 (상승 중)**. 다음=ep40~60+ 상한 확인 |
| **P29 (SDC 조건 라우팅)** | **설계 완료 (구현 대기)** | Soft-MoE LoRA 라우팅 비특화 진단 → label-free image-derived 조건 latent+prototype→FiLM gate(헤드라인), RBMA 신뢰도를 라우팅으로 확장(P29-B). 상세 [models/arch-evolution.md](../models/arch-evolution.md) P29 / 노벨티 [research/novelty-and-related-work.md](../research/novelty-and-related-work.md) §2.7 |
| **P30 (class-token decoder + reliability-anchored router)** | **구현 완료 (학습 대기, P28 종료 후 GPU 2,3)** | P28 실패분석(rare-class collapse: Water/Bridge=0; event/LiDAR 미사용 Δ≈0) 직격 → ① class-token decoder(SAM3-RBMA class-collapse break 이식, m_feat에 class query cross-attn) ② reliability-anchored 학습 modality router(상수수렴 방지, per-class). 두 모듈 CPU smoke PASS, 모델 wiring compile-only. config `b200-deliver_rgbdel_P30_physaug.yaml`. 상세 [models/arch-evolution.md](../models/arch-evolution.md) P30 / 노벨티 [research/novelty-and-related-work.md](../research/novelty-and-related-work.md) §2.8 |
| **P31 (Calibrated Dual-Reliability RBMA + MS-HR class-token decoder)** | **구현+P31.1 수정 완료 (B200 자동 launch 대기)** — 2026-07-03, develop 반영 | doc 20 P31-Seg core 우선순위 ①② 구현: [Seg-A] per-modal temperature + correctness-contrastive **calibration loss**(event/LiDAR AUROC .30/.22 수리) / [Seg-C] `ClassTokenDecoderMS`(simple-FPN {4,8,16,32} + 학습형 ConvTranspose HR pixel-embed + training-only aux CE @H/4) / [레버①] Hiera 마지막 3 block unfreeze(LR×0.1) / [레버②] **router 'decisive' reg**(uniform 라우팅 해소) / [Seg-B] consistency bias·rel-AMF는 기본 OFF(AUROC>0.5 조건부). **P31.1 (비판 리뷰 `/mnt/HDD2/src/logs/P31_review_20260702/` 검증 반영)**: P30-seg 실측 붕괴(Val 49.76@ep136/Test 44.10@ep146 = P29 대비 −13.4/−10.2) 확인 → **CTD aux-only 강등**(최종 출력=SAM decoder 복원, CTD는 training-only aux CE) + **per-modal reliability AUROC/router-w 학습 중 로깅**(tb/wandb `p31/*`) + **SDC OFF**. B200 watcher가 P30(ep~194/200) 종료 시 GPU 4-7에 자동 launch. config `b200-deliver_rgbdel_P31_physaug.yaml`. 상세 [models/arch-evolution.md](../models/arch-evolution.md) P31 |
| **P32 (CoRB — Corroboration-Biased Memory Attention)** | 🟡 **학습 plateau + 분석 완료**(2026-07-06, branch `worktree-p32-corrb` 미병합) | RBMA 신뢰도 신호를 self-entropy → **무학습 cross-modal corroboration(corr_veto)** 으로 교체(`LoRA_Sam_P32._compute_bias_source`, λ만 학습). **Phase 0 게이트 PASS**(corroboration이 event/LiDAR AUROC .30/.22→.54/.81 반전, [experiments/analysis/p32-phase0-results.md](../experiments/analysis/p32-phase0-results.md)). **학습 결과 미달**: Test **53.45@ep40** / Val **61.65@ep30** (P28 55.27/63.40·P31 54.75/63.20 대비 −1.8/−1.8, ep26~30 plateau). **분석 판정(핵심)**: "신호는 맞고 라우팅 실패" — corroboration AUROC는 좋으나 **drop-modality Δ[img6.2,depth15.6,event~0,lidar~0] = event/LiDAR 여전히 죽음(Mode C)**. soft attention-bias로는 feature/decoder가 약한 모달(competence≈0) 부활 불가, 오히려 P28 self-entropy(약모달 down-weight)보다 소폭 악화. 구조적 사망 class(Bridge/Water/Wall/Other IoU~0)=frozen-backbone ceiling. 산출물 `/mnt/HDD2/src/logs/P32_eval_20260706/`. **처방**: ① **P32-C(PruneMem: hard pruning+modality dropout)** 로 event/LiDAR 강제 사용(다음 단계) ② calibration 복원+corroboration 결합 ③ 구조적 사망=backbone unfreeze/CTD. config `b200-deliver_rgbdel_P32_physaug.yaml`. 상세 [models/arch-evolution.md](../models/arch-evolution.md) P32 / [experiments/analysis/p32-phase0-results.md](../experiments/analysis/p32-phase0-results.md) |

**📦 2026-07-28 리포 통합 + 재현 경로**: worktree 브랜치를 **develop 하나로 정리**했다(worktree 15→3, 로컬 브랜치 22→5). 삭제 브랜치의 원본 커밋은 전부 **`archive/<브랜치>` 태그 11개**로 보존 — 옛 브랜치를 찾으면 `git tag -l 'archive/*'`를 보라. **`26-drone-certificate`는 통합 대상이 아니며 유지**. 사용 중인 worktree 2개(`p34-det`·`p30-det`)는 다른 세션이 점유 중이라 보존했다. 폐기 브랜치에만 있던 고유 자산(**MUSES 공식 native-해상도 재채점기 `tools/eval_muses_official.py`** 등 도구 7종·config 5종·연구문서 6종)은 develop 택소노미로 회수했다. **정량 재현 경로 신설** = [`REPRODUCE.md`](../../REPRODUCE.md) + `bash scripts/reproduce_eval.sh <deliver|muses|muses-official|multiaqua|det>`. 상세·검증 내역 = [history-2026H2.md](history-2026H2.md) 2026-07-28 엔트리. ⚠️ 아래 P32 행의 "branch `worktree-p32-corrb` 미병합" 표기는 **옛 기록** — 해당 브랜치는 develop에 포함돼 정리됐다.

**열린 블로커**
- SAM3 ViT single-scale 한계 → SAM2 P28(val~55) 대비 격차 규명 필요.
- SAM3 최소 클래스(Pedestrian/Pole/sign/Dynamic/Water) 여전히 0 → `decoder_high_res`(FPN skip) 후속 실험 후보.
- P28 multiaqua B200 config 경로 검증.

**다음 마일스톤**: ① SAM3-RBMA 수렴 곡선 확보 → ② SAM2 P28 B200 학습 → ③ RBMA ablation(SoftMoE LoRA / SQG / AMF 제거 robustness).

---

### 2026-08-05 — P46 C3-only λ0.2 seed2 DELIVER 완주: 재현성 검증 실패, EPOCHS200 과다 발견

- **실험**: `jarvis-deliver_rgbdel_P46_ctr_c3only_lam02_seed2`(DELIVER 4모달 img/depth/event/lidar), jarvis GPU1,2,3. **04:43 완주, 200/200, Total 18:09:40**.
- **결과(legal)**: val-best **ep62** → val 67.74 / test **55.55**. final-iter **ep200** → val 65.71 / test **55.31**. best test 56.30@ep146은 **test-peeking이라 사용 불가**(참고 기록만).
- **판정**: **실패**. 두 legal 프로토콜 모두 내부최고 DELIVER test 56.62(P34/P36 fair) 미달(val-best −1.07, final-iter −1.31) — 원본 lam02 런(legal val-best 54.60/final-iter 55.69, 08-03 정정 — `experiments/analysis/2026-08-03-p46-c3only-lambda-sweep.md`)과 같은 미달 대역으로 재현되어 **λ0.2 SOTA 돌파는 재현성 검증에서 최종 반증됨**.
- **부수 발견**: val이 ep62 67.74 → ep200 65.71로 **−2.03 하락** — 138 epoch 추가 학습이 오히려 val을 악화시킴 → **λ0.2에 EPOCHS 200은 과함**, 후속 λ 실험 EPOCHS 재검토 필요.
- **DELIVER 최고는 여전히 P34/P36 fair val 67.74/test 56.62, 변동 없음.**

### 2026-08-04 — PQ 평가 경로 배선 (M2F 라우팅 + tools/eval_pq.py, 학습 무관)

- **범위**: 코드 + 스모크까지. **학습 미기동**(지시), push 없음(리뷰 후 develop 병합). 재학습 불필요 — 기존 ckpt의 query를 그대로 쓴다.
- **고친 문제**: 우리 최고 계보(P39.1-rank)는 `MODEL.M2F.ENABLE: true`로 `MaskQueryLiteHead`를 쓰는데, `model.panoptic_inference()`가 **`self.p43`으로만 라우팅**돼 있었다. 실전 config는 P43 off / M2F on이므로 **현 코드로는 우리 모델의 PQ를 낼 수 없었다**(P43 계열 ckpt로만 가능).
- **신규/변경**: `model.py`(활성 헤드 분기 — p43 → 기존 경로 그대로, m2f → 신규 `_m2f_forward_out`+헤드 호출, 둘 다 없으면 RuntimeError; `_resolve_thing_ids`; Cityscapes thing trainId 상수) · `m2f_head.py`(`panoptic_inference`에 `size`/`crop`/`crop_size` 추가) · `tools/pq_format.py`(신규 — AUPQ 포맷 writer + 표준 PQ 스코어러) · `tools/eval_pq.py`(신규 러너) · `tools/smoke_pq.py`(신규, 73 check PASS).
- **AUPQ 입력 형식(코드에서 확인, 추측 아님)**: COCO-panoptic json 2개 + `rgb2id` RGB PNG 폴더. category_id는 **Cityscapes labelIds**(스크립트 상수 `STUFF=(7,8,11,12,13,17,19,20,21,22,23)` / `THINGS=(24,...,33)` = trainIds 0~10 / 11~18 — **thing_ids 규약의 1차 근거**). AUPQ 전용 추가 입력 = GT `gt_uncertainty` 폴더 + pred `classConfidence`/`instanceConfidence`(pred 폴더 이름이 반드시 `labelIds`여야 문자열 치환이 성립). **confidence를 255로 포화시키면 n² 임계 셀이 전부 동일해져 AUPQ ≡ PQ** — 스모크가 공식 스크립트와 우리 스코어러의 일치를 실측(96.9 == 96.9)한다.
- **letterbox 정합**: MUSES val은 1080×1920 → 1920² 레터박스(ignore=255) → 1024² 리사이즈인데 **panoptic GT는 native 1080×1920**이다. `--geometry native`(기본)는 `tools/eval_muses_official.letterbox_valid_box`(왕복 증명 있음)로 **마스크 로짓 단계에서** stride4→1024²→패드 crop→1080×1920 순서로 역변환한 뒤 sigmoid/argmax/0.5 임계를 적용한다(이진화 후 리샘플하면 얇은 세그먼트가 부서지고 픽셀 소유 query가 바뀐다). GT와 해상도가 다르면 스코어러가 거부한다.
- **🔴 남은 블로커(코드 아님, 데이터)**: MUSES **panoptic GT 미보유**(`gt_panoptic`/`gt_uncertainty` 미다운로드 — plan.md #4 그대로). 배선·포맷·기하는 끝났고 실제 PQ 수치는 GT 확보 후 산출된다. GT json이 동봉돼 있으면 그걸 쓰고, 없으면 `--build-gt-json`이 Cityscapes `category*1000+instance` 규약으로 유도하되 **파생 category가 표에 없으면 즉시 중단**(추측 금지). test는 GT 비공개라 `--split test` 자체를 거부.
- **DELIVER**: 25클래스에는 공식 panoptic 규약이 없어 `thing_ids` 기본값을 **주지 않고** 명시 요구(`--thing-ids`), GT 없으면 예측만 쓰고 채점 안 함.

### 2026-08-04 — P47-2 UniBal(Uni-modal Balance, 구 D-2) 구현 완료 (학습 대기)

- **범위**: 코드 + config + 합성 스모크까지. **학습 미기동**(지시), push 없음(리뷰 후 develop 병합). 제안 정본 = [decisions/2026-08-03-p47-mub-muses-proposal.md](../decisions/2026-08-03-p47-mub-muses-proposal.md) §3 D-2. 네이밍 규칙 변경 반영해 코드·config는 `P47_2`/`p47_2`(주석에 "구 D-2" 병기).
- **신규/변경**: `semseg/models/reliadino/p47.py`(신규 — `UniModalHead`/`UniModalBalance`/`OGMGE`/`resolve_modals`) · `model.py`(P47_2 파라미터 8개 + `self.p47_2` 생성 + forward에서 `aux['p47_2_uni']` + `build_reliadino` 파싱) · `train_reliadino.py`(손실 합산·per-modal 로깅·OGM-GE step 결선) · `reliadino/__init__.py`(export) · `tools/smoke_p47.py`(신규) · `configs/hpca100-muses_rgbelr_P47_2_unibal_4modal.yaml`(신규).
- **🔴 구현 중 확인한 사실(설계 문서에 없던 것)**: base P39.1에 **이미 per-modal aux CE가 존재**한다(`FUSION.AUX_CE_WEIGHT` 0.5 × `fusion.aux_decoders`의 모달평균 CE). 그래서 D-2를 문자 그대로 "per-modal aux head + CE"로만 만들면 사실상 기존 항의 재구현이 된다. P47-2는 세 지점에서 분리했다: ① head를 reliability/router/calibration 신호원과 **분리**(기존 aux head는 `rel_cal`·`rbma_cal_loss`·P44 mutual-KL의 입력이라 "정확도"와 "보정"의 타협점으로 최적화됨) ② **모달별 가중**(`MODALS` × `LAMBDA_U` — 기존은 모달평균 고정이라 "RGB에만 더 걸어라"를 표현 불가. §1 진단이 지목하는 게 정확히 RGB 본류다) ③ OGM-GE 결선에 필요한 per-modal 성능치 노출. 이 판단이 틀렸다면 P47-2는 λ 재조정과 동치가 되므로, **ep30 즉검에서 per-modal acc가 모달별로 갈라지는지**가 1차 확인점이다.
- **계약 검증(스모크 전항목 PASS, `tools/smoke_p47.py` + `--ddp`)**: 키1 = uni-aux **단독 backward** 시 per-modal LoRA `b_q/b_v` **모달 슬라이스별** grad — `MODALS: all`이면 4모달 전부 >0, `['img']`면 img만 >0이고 나머지 **정확히 0**(모달별 독립의 실증). 추론 등가성 `|Δ|max = 0`(신규 state_dict 키도 `p47_2.*`뿐). 부수효과 0(다른 aux 손실 값 불변 + `encoder.forward` 호출 4회로 동일 = **추가 forward 없음** → ISSUE-028의 2-forward 문제 구조적 무관). DDP는 `find_unused_parameters=True`가 warmup 구간 미사용 head를 처리(스모크가 `WARMUP_EP=5`로 실제 재현).
- **OGM-GE(기본 off)의 DDP 함정**: gradient는 backward 시점에 이미 all-reduce된다 → rank마다 자기 배치로 잰 점수로 다른 k를 곱하면 **rank 간 파라미터가 갈라진다**. k 계산 전에 점수를 all_reduce(mean) 하도록 결선했고(전 rank 대칭·크기 M·step당 1회), 스모크가 rank별로 **다른** 점수를 주입해 k와 gradient가 모두 일치하는지 확인한다. P44 MMPareto와 동시 사용은 `RuntimeError`(둘 다 step 직전 `p.grad` 재작성).
- **메모리 실측(autograd saved-tensor 계측, dim 1024·1024²·4모달·BS1·bf16)**: **+51.7 MiB/스텝** + params 336 KiB(+AdamW 1.0 MiB) = A100 40GB의 0.13%. 초안은 head 앞 정규화에 `encoder.LayerNorm2d`를 썼는데, 그 구현이 파이썬으로 편 elementwise 체인이라 **모달당 full-size 중간텐서 3장**을 그래프에 남겨 증분이 2배였다 → `nn.GroupNorm`(융합 op, 리포 AuxDecoder/FPNSegHead 관례)으로 교체해 4.6배 절감.
- **DELIVER 보호**: DELIVER config에 `MODEL.P47_2` 키가 없어 `ENABLE=False` → `self.p47_2 is None`. 모듈 생성을 `__init__` **최말단**에 둬서 off일 때 init RNG 스트림도 안 건드린다(2026-07-21 ClassTokenLiteHead 중복 생성으로 seed 재현이 깨졌던 사고의 교훈). 현 DELIVER 최고 test 55.7(legal, **정정 2026-08-04: 57.05는 test-best로 무효**) 경로 무변경.
- **⚠️ D-1과 분리**: config에 `DATASET.PROJ_DIR`을 **넣지 않았다**(= SDK 기본 `projected_to_rgb`). 단독 변수 실험이며 합본(D-1+D-2)은 두 단독 결과 후 별도 config.
- **다음**: fresh-eyes 검수(conventions §"코드 검수 파이프라인" 1단계) → develop 병합 → A100급 4장 확보 시 기동 → ep30 즉검(per-modal acc 분화 + base 대비 −1.0 kill).

### 2026-07-29 — P46-CTR jarvis OOM 진단: 누수가 아니라 **warmup 계단** (ISSUE-028), 메모리 회계 5건 수정

- **접수된 증상**: `jarvis-deliver_rgbdel_P46_ctr.yaml`(all-on, BS1) 4090×4에서 ep1~5 정상(15.2GB, ep4 val 59.66) → **ep6 iter0 4-rank 동시 OOM**(23.47GiB). "에폭이 갈수록 서서히 증가하는 누수"로 접수.
- **판정 = 누수 아님**. C2_MCC/C3_PROTO `WARMUP_EP:5` + `for epoch in range(...)`(0-index) + 로그 `epoch+1` → **로그상 ep6 = epoch 5**가 보조 student branch·EMA teacher forward·주 forward prototype 손실이 **최초로 켜지는** epoch이다. ep1~5는 P39.1-base만 돌았으므로 15.2GB에는 **P46 비용이 0**이고, "ep1~5 대비 증가"라는 비교 자체가 성립하지 않는다. iter0에서 4-rank가 동시에 죽는 것도 스텝 누적이 아닌 구조적 peak 증가의 서명(EVAL_INTERVAL:2 → eval은 ep4에서 끝, ep5는 학습만).
- **계측**: CPU tiny 모델 gc live-tensor bytes로 12스텝 추이 — 수정 전 86.3MiB / 수정 후 69.5MiB, **둘 다 완전히 평평(단조증가 0%)**. P46에 단조 누수는 없고 아래는 전부 상수 오버헤드였다.
- **수정 5건(의미·게이팅·warmup 로직 무변경, 메모리 회계만)**: ① 보조 branch `_baux`의 backward **미도달** 서브그래프(m2f/vicreg/aux_ce/router — backward가 해제해 주지 않는다) 즉시 `del` ② 루프 지역변수(`logits`/`aux`/`total`/`_blogits`/`_tlogits`)를 iteration 끝에서 명시 해제 ③ EMA teacher의 eval 분석 탭 `_last_*`(~41MiB, 아무도 안 읽음) 호출마다 해제 — student 탭은 보존 ④ `PrototypeBank._sample` 인덱스-먼저/캐스팅-나중(gather): fp32 전체 사본 3장(108MiB) → 4.0MiB, 호출 2회로 **-208MiB**, 수치 bit-exact ⑤ eval 직후 `empty_cache()`.
- **근본 비용은 남는다**: peak에 student 그래프 2개가 동시에 산다. backward 분리는 **불가** — `find_unused_parameters=True`가 마지막 forward로 unused를 정하는 DDP 계약 때문에 보조 그래프에서만 grad를 받는 파라미터가 생겨 reducer가 정지한다(07-16 NCCL 데드락 부류). `GRADIENT_CHECKPOINT`는 ISSUE-027로 봉인. → 24GB 4090에서 BS1 all-on은 여전히 빠듯하며, 기동 전 `P46_MEM_LOG=1`로 ep5→ep6 계단 실측이 필요하다.
- **회귀 방지**: `tools/smoke_p46.py`에 G(teacher 캐시 해제)·H(PrototypeBank 등가성 `max|diff|=0`)·**I-a 스텝 간 참조 해제**(weakref, tolerance 없음 — **step1의 peak 지점**에서 판정해야 잡힌다. 스텝 종료 후에 재면 수정 전에도 다 죽어 있어 무력)·I-b 메모리 단조성 추가. I-a는 수정 전 5/5 생존 → 수정 후 0/5로 검출력 실측 확인. `--ddp` 포함 전항목 PASS.
- **교훈**: warmup이 걸린 모듈은 **warmup 이후 epoch을 최소 1회 통과해야** 자원 검증이 끝난 것이다. config 주석의 "BS1, OOM-safe per smoke test"가 그 오기록이었고 이번 사고의 실체다.
- 브랜치 `p46-oom-fix`(develop 기준). 사용자 리뷰 후 develop 병합 예정 — push 안 함.

### 2026-07-28 — 브랜치·worktree를 develop 하나로 통합 + 정량 재현 경로(REPRODUCE.md) 신설

- **통합 범위**: worktree 15개 → 3개, 로컬 브랜치 22개 → 5개. 삭제분은 전부 `archive/<브랜치>` 태그 11개로 보존(`git tag -l 'archive/*'`). **`26-drone-certificate`는 사용자 지시로 통합 대상에서 제외**하고 그대로 유지.
- **사용 중이라 보존한 worktree 2개**: `p34-det`(jarvis P39rf det 학습 모니터링 프로세스 15개 상주), `p30-det`(3개). 다른 세션이 실제로 점유 중이라 제거하지 않았다.
- **회수한 고유 자산**(폐기 브랜치에만 있던 것): `tools/eval_muses_official.py`(MUSES 공식 native 1080×1920 재채점기 — develop에 대응물이 없던 유일 평가기), `tools/{viz_features_full,probe_det_features,compare_muses_projections,muses_motioncomp_analysis,muses_pixelmean_check,project_muses_dgfusion}.py`, `configs/hpca100-muses_rgbelr_P34_reliadino.yaml`, `configs/det/det_P29_{egofill_bengio,indoor_jarvis_v2,indoor_jarvis_v3}.yaml`, `configs/det/{det_P34_final_full_local.yaml,README_det_training.md}`, 연구 문서 6종(→ decisions/ det/ experiments/analysis/ research/ 로 이관·MOC 등록). det_eval PNG 24장(19MB)은 미디어 규약대로 git에 넣지 않고 태그로만 보존.
- **이식성 수정**: det config 7개의 `MODEL.COCO_CKPT` 절대경로(`/SSDb/...`) → repo-상대 `weights/rf-detr-large-2026.pth`. hpca100 MUSES config 2개의 `TEST.FILE`이 사망한 b200 경로(`/NHNHOME/...`)를 가리키던 것 → `DATASET.ROOT`와 일치시킴.
- **재현 경로 신설**: `REPRODUCE.md` + `scripts/reproduce_eval.sh <deliver|muses|muses-official|multiaqua|det>`. 기존 평가 진입점만 호출하고 데이터 경로를 덮어쓴 임시 config를 생성하는 방식(원본 `configs/` 무변경). 기대 수치는 `.claude_logs` 실측값만 기재하고 미확인분은 TODO로 명시.
- **검증**: 회수 도구 7종 `py_compile`+`--help` 7/7 통과, config 5종 `yaml.safe_load` 통과 및 모델 식별자 실존 확인, 이관 문서·MOC 상대링크 0 broken, `reproduce_eval.sh` `bash -n`·usage·DRY_RUN(4/5 rc=0; multiaqua는 P9 ckpt가 정규 웨이트 루트에 부재해 의도된 에러 종료).
- **재현 과정에서 잡은 결함 2건**: ① `val_det.py --score_thresh` 기본 0.3이 `train_det.py`(임계값 없음)와 달라 기록된 AP50 0.9321이 재현되지 않음 → 스크립트가 `0.0`을 명시. ② 빈 GPU 자동선택이 `nvidia-smi` 오류 문자열을 그대로 GPU 인덱스로 넘겨 **GPU0(타인 학습)에 얹힐 수 있던 결함** → 숫자 목록이 아니면 중단하도록 방어 추가(현재 이 박스가 NVML mismatch 상태라 실제 발동 확인).
- **CLAUDE.md §1.7의 "P37 병합 대기" 경고 해소**: 9c5e2cc가 develop 조상임을 확인(CEFRHead·classtoken·P37 configs 모두 develop 보유).
- 코딩은 labcode(연구실 계정) 워커 2개에 파일 집합을 분리해 병렬 위임했고, 합격 판정·수치 검증은 이 세션에서 직접 수행.

### 2026-07-25 — P43 PanopticDual + P44 BMR + P45 FogStyle 구현 완료, develop 병합

- P43/P44/P45 구현 완료, develop 병합 35ddbe0(+config 3e3b54f). 제안 문서 = [decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md](../decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md)(§7 토론 반영 포함).
- P43: `semseg/models/reliadino/panoptic_head.py`(MaskClsHead) + encoder.py multi-depth lateral(5/11/17) + model.py 배선, 독립 주손실 `L = L_pixel + λ(t)·L_mask`. 합성 스모크(`tools/smoke_p43.py`) 전건 PASS. PQ 실측은 MUSES panoptic GT 부재로 TODO.
- P44: `mmpareto.py`(gradient 통합) + `p44.py`(mutual KL/coverage 마스킹/presence 재정규화/P45 fogstyle). 스모크(`tools/smoke_p44.py`) 86 assert PASS. 구현 기록 = [models/p44-bmr-implementation.md](../models/p44-bmr-implementation.md).
- 병합 후 P43+P44+P45 동시-on 통합 검증 PASS. 학습0 검증 2건(`tools/analyze_router_coverage.py`)이 hpca100 GPU2/3에서 실행 중(별도 세션 회수 예정). 배치 = P43-MUSES가 hpca100 GPU2,3 첫 슬롯.

---

### 2026-07-24 — P43~P45 CVPR SOTA 제안 등재 (딥리서치 6축 교차)

- 멀티에이전트 딥리서치 6기 병렬(모달불균형/상호증류/fog/panoptic/condition-adaptive/SOTA지형) → [decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md](../decisions/2026-07-24-p43-p45-cvpr-sota-proposal.md).
- 핵심 판정: **MUSES mIoU는 융합에 죽은 SOTA 축**(1위 미발표 카메라단독 GtA 82.39, Codabench 실측), **PQ가 유일한 현실적 SOTA 축**(1위 DGFusion 61.03, frozen-VFM 참가자 0, 우리는 PQ 산출 불가 상태).
- 3안: P43 PanopticDual(dual-head 공동학습, PQ 58~61 착륙 지대) / P44 BMR(MMPareto+peer 증류+MCRM, P42 후계) / P45 FogStyle(FIFO 이식 토글). 대기열 #10/#11. 게이트 전부 사전등록(ep30 조기 kill 포함).

### 2026-07-21 — P37~현재 코드 전수조사 완료: 확정 21건(critical 2·major 6·minor 13), 12건 develop 수정 반영

멀티에이전트 32기로 P37~현재 코드를 전수조사(발견→반증검증 2단계). **확정 21건**(반증 3건 별도), **12건은 이미 develop에 수정 커밋 반영**.

**critical 2건(수정됨)**:
- **ISSUE-026**: ColorAugSSD brightness가 uint8(0-255) 입력을 [0,1] 클램프 → 발화 샘플(p=0.5)의 RGB가 백색 상수로 붕괴(사실상 RGB-dropout 0.5). **영향은 07-16 커밋 이후 `DGFUSION_AUG:true` DELIVER 학습 전부** — jarvis P37a-DELIVER, bengio P37a/b(사망런), **hpca100 P38-DELIVER 200ep 완주분(=P38 게이트 미달 판정에 쓰인 그 런)**, **hpca100 P39-DPC resume(현재도 오염 상태로 학습 중)**, yeon 스모크들. **MUSES 전 계보는 무영향**(`DGFUSION_AUG` 키 자체가 없음). ⚠️ 재해석: P36 fair 게이트(67.74/55.62)는 07-16 이전 학습이라 정상 RGB — **P37+/P38/P39 DELIVER와 P36의 비교는 불공정했음** → **P38-DELIVER "게이트 미달 −1.63" 판정, P39-DELIVER "−1.63 thin-class 퇴행" 판정 모두 보류**. P39.1부터 픽스 적용 첫 클린 DELIVER 런.
- **ISSUE-027**: `GRADIENT_CHECKPOINT=true` 시 timm non-reentrant 재계산이 stale `active_modality`(backward 시점엔 마지막 모달로 고정)로 LoRA를 재실행 → 비최종 모달 gradient가 잘못된 파라미터 경로로 오염(무경고). 팀이 bengio에서 실증해 config 주석("절대 true 금지")은 있었으나 코드 가드가 없었고 체크인 configs 9종에 `true` 잔존. 수정 = encoder 강제 off 가드 + configs 9종 `false`. 실피해는 bengio 사망런·yeon 스모크 등에 한정.

**major 6건 요지**: det seam 2곳 tanh(γ) 게이트 생략(P39.1 잠복, 헬퍼로 통일) / val.py CEFR ckpt가 λ2=0으로 평가되던 버그(**P37a-CEFR 분석·판정 재검증 필요 가능성**) / module_ablation cross-generation no-op 토글 오판 가드 / fog audit 키메라 측정 중단 가드 / panoptic overlap 표준 M2F 정정 (나머지 1건 포함, 상세는 각 커밋 참조).

**minor 13건 중 수정분 요지**: epoch 경계 grad 유출, vicreg fp32 강제, tb 로깅 누락 3종, classtoken 중복 생성 가드, eval_per_domain exit code 정정 등.

**미수정 기록**: `last_checkpoint`가 eval 후 미갱신(resume 시 top-k 불일치 가능, minor) — 후속 처리 대상.

**조치**: `experiments/plan.md` 실행 중 표에 hpca100 P39-DPC resume 오염 표기 + 사고 기록 1줄, 대기열 #1(P39.1)에 클린런 표기. `issues/issues-and-fixes.md`에 ISSUE-026/027 등재(인덱스+본문), ISSUE-024에 전수조사 언급 1줄 추가. 상세는 [issues/issues-and-fixes.md](../issues/issues-and-fixes.md) ISSUE-026/ISSUE-027, [experiments/plan.md](../experiments/plan.md).

---

### 2026-07-21 — ISSUE-025: MUSES radar 디코딩 3중 버그 발견 + develop 수정 완료

P39 4모달(rgbelr) radar 기여 재검토 과정에서 radar 디코더 경로 실측 검증 중 발견(jarvis radar 75파일 실측). **3중 버그**: ① `_open_radar`가 자체 구현 없이 `_open_lidar`로 폴스루 ② 데이터셋 디스패치(`__getitem__`)가 radar를 `_open_radar`가 아니라 `_open_lidar`로 직접 라우팅해 `_open_radar` 자체가 죽은 코드 ③ 결과적으로 radar range가 `LIDAR_RANGE_MAX=100m`에 클립(실측 유효픽셀 2.76% 포화 — radar 센서 실제 캡 = 정확히 150.0m 확인) + height 채널(radar는 전 픽셀 0)이 정규화 후 0.25 상수 평면으로 오염.

**수정**(develop, merge 80d65a0 계보): `RADAR_RANGE_MAX=150.0` 클립 상수 도입, ch3(height)를 radar에서는 occupancy 마스크로 대체, 디스패치에서 radar를 `_open_radar`로 정상 라우팅. lecun 세션의 동시기 미검증 픽스(`lecun-wip-20260721`)와 방향은 같으나 독립 실측 검증 후 재작성.

**영향 범위**: **4모달(radar 포함) 실험만 오염** — P34 4모달 test 78.256("radar 유해 −0.72" 판정은 broken decoder 기준이라 보류), diag_D zeroradar 계열, P39 4모달(jarvis 진행 중, "+0.86"은 broken-radar 하한 취급, 완주는 그대로 진행해 기준선 보존). **3모달 전 계보는 무영향**(P34-3모달 78.979 / P37a / P38-m2f 79.025 / P39-3모달 78.881 등 — radar 미사용, lidar/event/camera 디코더는 원래 정상). 제출 수치 중 오염은 P34-4모달 1건뿐.

**후속**: 대기열에 "P39-4모달 radar-fix 재실험"을 P39.1/P40 다음 순위로 등록([experiments/plan.md](../experiments/plan.md) #3) — 픽스 후 radar 기여 재측정으로 P34 판정 확정/철회. 상세 = [issues/issues-and-fixes.md](../issues/issues-and-fixes.md) ISSUE-025.

---

### 2026-07-21 — MUSES fog per-scene 감사 완료 → 파국장면 가설 기각, P39.1 투입 GO

P39-DPC ep146 vs P38-m2f ep156 fog(n=58)/night(n=100) per-image mIoU 분포 감사(`tools/p39_fog_scene_audit.py`, jarvis GPU6). worst5도 조밀(fog worst ~51+, skew≈0) — 소수 파국 장면이 평균을 끌어내리는 패턴 없음, **가설 기각**. fog 약점은 장면 품질이 아니라 **희소 클래스의 조건부 전멸**(traffic light/rider/train 0@fog)로 판정, 헤드룸 추정 하향 조정. **P39.1 투입 판단: GO**(rank 수리 근거인 공식 test fog_night −12.05는 per-scene 문제가 아니므로 유효). 상세 = [experiments/analysis/2026-07-21-p39-fog-scene-audit.md](../experiments/analysis/2026-07-21-p39-fog-scene-audit.md), 산출물 NAS `analysis_logs/P39_fog_scene_audit_20260721/`. plan.md #1 선행조건 갱신 = fog 감사 완료·GO, trunk_exp-off 재측정은 무효 판정으로 취소(ep30 rank 게이트가 대체).

---

### 2026-07-21 — P39.1(rank 수리) + P40(RCA) 구현 완료 (학습 대기)

**배경**: P39-MUSES 표준분석(2026-07-21)이 **lidar effective-rank 4.7 붕괴**(adapter가 압축 주체, feat_cos 0.115)와 **fog_night 62.68 붕괴**(P39 제출 최저, 전 조건 최저)를 지목. 관련연구 딥리서치 3편(rank collapse / modality imbalance / fog 물리)으로 원인을 교차검증해 제안·구현. 제안 문서 = [decisions/2026-07-21-p39_1-p40-rank-rca-proposal.md](../decisions/2026-07-21-p39_1-p40-rank-rca-proposal.md)(등재 완료).

**딥리서치 대응 요지**: ① lidar rank 붕괴는 **선형 cascaded 경로(V1 선형 투영 + LoRA BA)의 암묵적 저rank 편향**(deep matrix factorization/DirectCLR, LoRA intruder dimensions 문헌)과 정합 — 단순 r 상향은 rsLoRA 없이는 무효. ② 카메라 편중·fog에서 lidar 대체 실패는 **modality laziness/imbalance** 문헌 전반과 일치하되, frozen backbone이라 gradient-modulation류는 지렛대가 없고 **무조건 드롭아웃은 역효과가 실증**(우리 P33 no-op와 정합) — 조건부 강모달 감쇠 + 약모달 보조손실만 유효. ③ fog에서 가장 죽는 센서는 lidar 자신(물리 상한 존재) — "lidar로 fog를 전부 메운다"는 목표는 비현실적, P38 수준(fog_night 74) 복원이 현실 목표. ④ 조건부 모달리티 드롭아웃 자체는 선행(OPM/SGMA)이 있으나, **자기추정 per-sample 신호 + dense prediction + frozen-VFM 제약** 조합은 미점유.

**P39.1 (즉시 수리, 주 변수 1개)**: P39-DPC 위에서 V2(modal-token attention)·V3(앵커)·V4(쿼터)·router 직접감독·deep-sup은 동결. **R-1(주 변수)**: V1 트렁크 결합 `fused += P_m(f_m)`(선형)을 `fused += tanh(γ_m)·MLP_m(f_m)`(LN→1×1→GELU→1×1 + 모달별 스칼라 γ, **init 0.1**)로 교체 — γ=0(완전 zero-init)이면 tanh(0)=0이라 MLP가 첫 스텝부터 gradient를 못 받아(키1 "zero-init 잔차 사장" 재판) 학습이 시작되지 않음을 스모크로 확인, 0.1로 절충. **R-2**: per-modal 토큰 VICReg var+cov(lidar 가중×1.0/기타×0.25, λ_var 0.1/λ_cov 0.01, 2048 서브샘플, fp32) — lidar rank 붕괴 직접 복원용. **M-2**: gate/calib/veto config off(fog_night ablation에서 유해로 재판정된 것 반영). eval마다 per-modal effective-rank(RankMe) 로그(`p391/rank_*`) 추가. **R-3(조건부 2차, 미구현)**: ep30 게이트 미달 시 r 8→16 + rsLoRA + AdaLoRA 직교항으로 재기동.

**P40 (RCA-Fusion, 신모델·논문 주장 모듈)**: P39.1 위에 조건부 감쇠 추가 — **C-1** lidar 리턴 유효성(입력 유도 내부 신호) → 가드/분석. **C-2** 학습 중 자기추정 rel(img)가 배치 하위 분위(30%)인 샘플의 img feature를 soft 감쇠(α 0.1~0.5, hard-zero 금지, curriculum warmup 20ep). **C-3** 감쇠 샘플 한정 lidar readout 보조 CE(w=0.5, gradient 출구). **C-4** 사전 검증: fog_night rel AUROC(img) ≥0.75 확인(학습 전 게이트, 미달 시 C-1 통계 신호로 대체). 서사: 신뢰도 기계를 5세대(P28→P39) 실패한 "추론-시 재가중"에서 "학습-시 조건화"로 이동 — 외부 신호 0 유지.

**판정 게이트(사전 등록)**: P39.1 ep30 = **lidar effective-rank ≥15** & **fog_night drop-lidar ≥4.0**(미달 시 R-3 재기동, R-1/R-2 모두 무효면 V2를 원인으로 전환). P40 = MUSES **test ≥79.025**(P38-m2f 현 최고) & **fog_night ≥74**(P38 복원) · DELIVER = P36 fair(val 67.74/test 55.62) + thin-class 유지.

**검증**: 합성 스모크 **PASS** — RCA pick 발생, C-1 가드(lidar 부재 샘플 제외) 동작, vicreg/readout 손실 유한, γ/MLP grad 흐름, eval 결정론, linear 모드(구 V1) 하위호환.

**config 5벌**: `configs/jarvis-muses_rgbel_P39_1_rank.yaml` / `configs/hpca100-deliver_rgbdel_P39_1_rank.yaml` / `configs/jarvis-muses_rgbel_P40_rca.yaml` / `configs/hpca100-deliver_rgbdel_P40_rca.yaml` / `configs/yeon-deliver_rgbdel_P40_rca_smoke.yaml`(아키 동일 = 단일 모델 제약). 커밋 **ac5c7fe**(develop). 대기열 갱신 = [experiments/plan.md](../experiments/plan.md) #1(P39.1)/#2(P40) — 선행 = 분석 세션 몫인 fog per-scene 감사 + trunk_exp-off rank 재측정 2건(학습 0). 상세 아키텍처 = [models/arch-evolution.md](../models/arch-evolution.md) P39.1/P40.

---

### 2026-07-20 — P39 Dual-Path Compete 구현 완료 (학습 대기)

**배경**: P38(MaskQueryLite)이 게이트(P36 fair 대비 + thin-class) 미달로 판정됨에 따라, P30~P38 계보에서 반복된 5개 실패 패턴(키1 zero-init 잔차 4연속 사장 / 키2 router 유일 실적+co-adaptation / 키3 FUSED rank 7/256 병목 / 키4 문제 위치가 클래스축·도메인축으로 상이 / 키5 event 기여가 데이터셋 속성)을 규칙으로 역변환해 P39를 설계. 제안 문서 = [decisions/2026-07-20-p39-dual-path-compete-proposal.md](../decisions/2026-07-20-p39-dual-path-compete-proposal.md)(등재 완료). **user 지정 제약**: 단일 아키텍처로 DELIVER·MUSES를 모두 커버 — 데이터셋 적응은 학습된 모듈로만.

**구조 (P38 대비 변경 5개, 전부 토글)**: **V1** trunk rank expansion(`fused' = fused + Σ_m P_m(f_m)`, small-random init) — 게이트 뒤 소실된 모달 부분공간을 주 경로에 복원. **V2** modal-token query attention — m2f query가 fused map 대신 per-modal 토큰 합집합에 직접 cross-attend해 융합 병목(rank 7)을 우회, det 폴백 유지. **V3** anchored+free query — 100개 중 K개는 클래스 고정 할당(Hungarian 없음, P37b 방식+직접 감독)으로 thin-class Hungarian 기아 제거, 나머지는 자유 Hungarian. **V4** balanced point sampling — mask BCE/dice 샘플링에 클래스당 최소 쿼터 256pt(thin 마스크 소멸 방지). **V5** compete-and-arbitrate — zero-init β 잔차 결선을 폐기하고 **path dropout 경쟁**(dense-only CE 25% / query-only CE 25% / 결합 CE 50%)으로 학습, 추론은 **per-class 학습 중재** `final_k = dense_k + softplus(Λ_k)·query_k` + **router 직접 CE(w=0.4)**로 router를 자립 기여로 전환.

**판정 게이트(사전 등록)**: DELIVER = P36 fair(val 67.74/test 55.62) + thin-class 복원(Wall≥13/Water≥9.5/RailTrack≥62, P36 수준) · MUSES = **P38 val 82.22 이상**(신규 내부 최고). 모듈 판정 = `module_ablation.py` 토글 즉검(`p39_query_off`/`p39_trunkexp_off`/`p39_anchored_off`/`router_off`, 완주 후 발견 금지, |Δ|>0.5 & agreement<0.99 no-op 기준). **ep30 조기판정** 규칙 적용(2026-07-16 EPOCHS 사고 규칙 준용).

**검증**: 합성 스모크 **PASS** — 5지점 grad 흐름, 토글 5종 전부 유효, det(query-only 등) 폴백 확인, β/Λ 초기화 경로에서 P38 호환 등가성 확인. **실데이터 스모크 미실행**(yeon 배치가 본학습 선행조건).

**config 3벌**: `configs/hpca100-deliver_rgbdel_P39_dpc.yaml`(200ep) · `configs/jarvis-muses_rgbel_P39_dpc.yaml` · `configs/yeon-deliver_rgbdel_P39_dpc_smoke.yaml`(2ep). 커밋 **c31dcd5**(develop). 대기열 등재 = [experiments/plan.md](../experiments/plan.md) 대기열 #1(hpca100은 P38-DELIVER 종료·판정 후 그 슬롯, jarvis는 P38-MUSES 완주 후 이어달리기). 상세 아키텍처 = [models/arch-evolution.md](../models/arch-evolution.md) P39.

---

### 2026-07-18 — P38 MaskQueryLite hpca100 본학습 launch + bengio P37a/b 사망 확정 + hpca100 WIP 보존

**seg-P38 본학습 launch**: hpca100 GPU 0-3(A100×4)에서 develop @c3d1184 기준 본학습 기동. EPOCHS 200, config `configs/hpca100-deliver_rgbdel_P38_m2f.yaml`, launch 스크립트 `launch_p38_m2f.sh`, log `logs/hpca100-deliver_rgbdel_P38_m2f/run_20260718_033931.log`(서버시간 03:39:31 ≈ KST 12:39경). ~0.77s/it·497it/ep → **ETA ≈24-26h, 07-19 완주 예상**. 기동 검증 통과(iteration 실제 전진 342→420/497, rank0 포함 4GPU util 83-100%·메모리 25GB, 에러 0, M2F ENABLE 확인, params 355.4M/trainable 52.3M). 판정 게이트 = P36 fair(val 67.74/test 55.62) 대비 + thin-class(Wall/Water/RailTrack) IoU. `~/SSDb/jemo_maeng/dset/DELIVER`(13118MB)가 hpca100에 스테이징 완료(yeon→릴레이, .DONE 검증)돼 이후 세션은 재스테이징 불필요.

**실데이터 2ep 스모크 병행**: yeon GPU0에서 진행 중(log `/SSDb/jemo_maeng/src/p37_test/logs/p38smoke_20260718_121834.log`, 10.2GB@bs1GPU, ETA ~2h) — 본학습 launch 전 선행조건이던 실데이터 미검증을 메우는 용도, 완주 시 GPU0 반납하며 수치는 참고용.

**bengio seg-P37a/b 사망 확정**: GPU5 HW 고장으로 인한 노드 CUDA 전체 장애가 재부팅 후에도 SSH 미복귀로 확정 — bengio분 seg-P37a/b는 ep1~2에서 종료. jarvis에서 재기동된 P37a→P37b 체인이 계보를 승계(남 세션 소관, 수치는 갱신하지 않음).

**hpca100 로컬 WIP 보존**: seg-P38 launch 전 hpca100 체크아웃에 남아있던 타 세션의 미커밋 MUSES 작업을 wip 커밋(3e7fd68)해 브랜치 `hpca100-wip-20260718`로 보존, GitHub에 push(릴레이). hpca100 체크아웃은 develop @c3d1184로 전환 — 원 세션이 회수 가능.

---

### 2026-07-17 — P38 MaskQueryLite 구현 완료 (학습 대기)

**배경**: P36 공정 레시피(GATE·VETO·CALIB·ROUTER on / ATTN_BIAS·CONSISTENCY off / PHYSAUG off / DGFUSION_AUG on)를 동결한 채 **Mask2Former-lite query head** 하나만 추가해, head confound를 제거한 1-변수 비교를 구성. 동기 3가지: ① DGFusion/CAFuser는 OneFormer(mask-classification) 스택이라 MUSES 주표가 PQ인데 우리 per-pixel head는 구조적으로 PQ 산출 불가였음 → mask-cls 전환으로 해소 ② mask-cls는 문헌상 thin/희소 클래스(Wall/Water/RailTrack)에서 +1~3 mIoU 우세 ③ head를 통제 변수로 고정해 남는 성능차 = 신뢰도 라우팅 융합의 몫으로 귀속 가능.

**구현**: 100 learned query, 6-layer masked cross-attn(gated fused stride-16 map 위, P37b `_TokenDecoderLayer` 재사용) + 공유 cls(K+1)/mask-embed head + deep supervision. attn mask = 이전 layer의 공유-head mask 예측을 stride4→16 리사이즈(Mask2Former 관행). 손실 = Hungarian(scipy) 매칭 + CE(no-obj weight 0.1) + point-sampled BCE/dice(가중 2/5/5, 12544 pts), 모델 내부에서 계산해 `aux['m2f_loss']`로 노출(trainer LOSS_W 0.5). 최종 출력 = `conv_head + β·sem_query + router_alpha·routed`(β zero-init) → 시작 시 P36과 **byte-identical**(합성 스모크 |on−off|max=0.0로 검증). 파라미터 ~5.2M. `panoptic_inference()`(표준 M2F 후처리) 포함 — MUSES PQ 산출용.

**파일**: `semseg/models/reliadino/m2f_head.py`(신규), `model.py`/`train_reliadino.py`(배선), `configs/bengio-deliver_rgbdel_P38_m2f.yaml`(200ep, 768², bs2, 8-GPU 상정), `configs/yeon-deliver_rgbdel_P38_m2f_smoke.yaml`(2ep). 커밋 **3bb2c41**(develop 병합 tip 6d922bd).

**검증**: 로컬 합성 스모크 **PASS**(fwd/bwd 유한, query/cls grad 흐름 확인, β-zero 등가성 exact, panoptic 경로 동작). **실데이터 스모크는 미실행** — yeon 8-GPU 전부 다른 실험(det_P37 등)에 점유되어 있어 유휴 GPU 확보 전까지 보류. 대기열 등재 = [experiments/plan.md](../experiments/plan.md) 대기열 #7. 상세 아키텍처 = [models/arch-evolution.md](../models/arch-evolution.md) P38.

**발견 이슈(신규 등재, ISSUE-024)**: P37b `classtoken.py`의 `mask_proj`(attn-mask 예측기)가 threshold 비교(비미분)로만 쓰여 gradient를 전혀 받지 않음 → 영구 random init, masked attention이 사실상 random 마스킹으로 동작(NaN guard + layer1 unmasked 덕에 치명적이진 않음). P38 `m2f_head.py`는 공유-head 예측 리사이즈 방식으로 처음부터 올바르게 구현. P37b가 kill-gate 생존 시 동일 방식으로 후속 수정 필요 — 상세 [issues/issues-and-fixes.md](../issues/issues-and-fixes.md) ISSUE-024.

**미해결**: bengio 여전히 SSH 불통(GPU5 HW 고장 추정) — seg-P37a/b 생존 미확인 유지, P38 launch 우선순위는 P37 지속 다음.

---

### 2026-07-15 — RA-L 논문 트랙 개시 (세션 "MMSAM | *Paper")
- NAS 볼트 `_paper_submission/` 생성, RA-L 템플릿(ieeeconf.cls/IEEEtran.bst) 적용, 멀티에이전트 워크플로우(10 agents)로 abstract~conclusion 전 섹션 + references.bib + TikZ 그림 3종 + figure_plan 작성, pdflatex 컴파일 통과 (초안 v1, 9p).
- PDF 열람 = `_paper_submission/ReliaDINO_RAL_latest.pdf` (스텝마다 갱신). 타 세션 실험 슬롯 8개 = [research/ral-paper-plan.md](../research/ral-paper-plan.md).
- ⚠️ 초안은 P36 headline으로 작성됐으나 07-15 최종 판정(legal 최선 = P34 val 68.19/test 56.62, test-SOTA −0.09 미달·57.60 철회)에 따라 P34 재중심화 + 주장 완화 리라이트 예정(사용자 피드백 대기).

### P29·P31·P32·P34 표준분석 종합 완료 (동일 프로토콜 4모델) — 2026-07-12

lecun GPU0-3에서 표준 분석항목 1-4 풀 파이프라인 실행 완료. **종합 = [experiments/analysis/2026-07-12-p29-p34-standard-analysis.md](../experiments/analysis/2026-07-12-p29-p34-standard-analysis.md)**, 산출물 = NAS `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/` (⚠️ HDD2 ISSUE-023 MFT 고갈 **재발** — 쓰기 불가, NAS 대체). 헤드라인: ① **P34(ep40 스냅샷) 전 도메인 1위**(mean 53.96, +1.75 vs P29) + Water 0→12 부활 = ISSUE-008(frozen backbone ceiling) 실증 ② SAM2 계열 피쳐 **rank-1 붕괴**(depth 1.1, fused 1.3) + 모달 비정렬(CKA~0.1) vs DINOv3 rank 10-20 + 정렬(0.85) ③ additive-bias 3세대 연속 no-op(P32 CoRB·P31 RBMA-eval·P34 λ1/λ2) vs **P31 router +10.7~13.8 유일 대형 기여** ④ P31 calibration loss만 geometry AUROC 수리(lidar .38→.97). 구 P29 per-domain 로그(mean 59.06)는 프로토콜 상이 확정 — 폐기. 발견 버그 수정: val.py num_classes(DELIVER=25), pipeline --label, feature_stats 채널 수 상이. P34 분석 지원(빌더 분기·eval 스태시·mm_lora 패턴·fusion 토글 5종) develop 반영.

### 표준 분석항목 1–4 도구 스위트 완성 (모델 분석 전담 체계) — 2026-07-12

**배경**: 사용자가 Seg SOTA 도달을 위한 **모델 분석 전담** 지시 + 표준 항목 4개 지정 (① VFM adapter 모달 적응도 ② 모달별 피쳐 수치+시각화(전체 테스트셋) ③ fusion/모듈 전후 비교 ④ 모델별 클래스×도메인 격차→극복 지점). **P31/32/33/34+ 공통 재사용**이 요구사항.

**산출물** (`feat/seg-analysis`→develop): worktree-p30-det의 4차원 파이프라인(seg_analysis_pipeline/adapter_health)을 develop에 포팅 + 신규 도구 4종으로 갭 마감 —
- `tools/modal_adaptation.py` (D3B, 항목①): adapter 출력이 additive인 점을 이용한 **adapter on/off A-B** — per-modal Δfeat/Δcos/Δacc로 non-RGB 적응도 직접 측정
- `tools/feature_stats.py` (D2N, 항목②): full-testset per-modal 수치 통계 — norm/dead-channel/effective-rank/cross-modal CKA + fused 통계 + PCA png
- `tools/module_ablation.py` (D5, 항목③): 모듈 toggle 전후 per-class ΔmIoU + fused-feat cos/shift — **no-op 모듈 감지기**(ISSUE-022류) 겸용
- `tools/compare_models.py` (항목④): N모델 D1 산출물 통합 → STRUCTURAL/DESIGN-GAP/DOMAIN-GAP/SOLVED 자동 분류 digest. **실데이터 검증 완료** (P29 ep100 vs ep146: STRUCTURAL=Ground/Other, Water 16pt 격차 검출)
**canonical 문서 = `tools/README_seg_analysis.md` 상단 매핑표** (experiments/00_MOC.md 등재). 원칙: 새 모델 분석 코드를 새로 짜지 말고 이 매핑으로 실행, 부족하면 도구를 확장. 산출물은 `/mnt/HDD2/src/logs/<model>_eval_<date>/` 누적.

### 차세대 아키텍처 브레인스토밍 + deep-research 완료 — 2026-07-08

**산출물**: `research/vault/material/brainstorm_next_arch_20260708.md` (proposal, 미승인). 내부 문서 전수 + 신규 deep-research 2트랙(VFM/fusion) 기반 후보 카드 5개(A DINOv3-RBMA / B SAM2-RBMA v2 / C SAM3-RBMA 2.0 / D C-RADIOv4 / E Det-deformable) → **추천 top-2 = A(본명)+B(안전판, 병행)**. 선행 검증 실험 6건 제안(최우선 = B-1: 학습 없는 consistency-신호 AUROC 스왑). doc 12 §5·doc 10 상단에 포인터 기록. 다음 액션 = 사용자 승인 + B-1 실행.

---
### P32 (CoRB) 구현·학습·분석 — corroboration 신호는 OK, 라우팅 실패 — 2026-07-06

**배경**: P32 로드맵(doc 23 seg-arch-proposals-P32, `worktree-p32-corrb` 브랜치, branch `worktree-p32-corrb`) §7 step 1-2. RBMA self-entropy(event/LiDAR anti-calibrated AUROC .30/.22)를 무학습 cross-modal corroboration으로 교체.
**구현**: `tools/eval_reliability_auroc.py`(Phase 0 진단) + `LoRA_Sam_P32(LoRA_Sam_P31)._compute_bias_source` override(corr_veto = leave-one-out 합의 Bhattacharyya + unique-info veto blend, temperature-free, config `CORROBORATION.ENABLE`, OFF→P31 byte-identical) + `val.load_model`에 P29~P32 structural threading 미러링(eval mismatch 수리) + config `b200-deliver_rgbdel_P32_physaug`(순수 ablation: P28 base+corroboration). 검증: py_compile·수식==검증도구(4.7e-6)·B200 GPU smoke.
**Phase 0(무학습 게이트) PASS**: P28 self-entropy [.77,.62,.30,.22] 재현 → corroboration이 event/LiDAR를 .54/.81로 반전. v2 재측정으로 신호형=corr_veto 확정(P31 depth workhorse .90→.28 붕괴를 veto가 .71 회복). 상세 [p32-phase0-results.md](../experiments/analysis/p32-phase0-results.md).
**학습 결과(B200 4-GPU DDP)**: plateau **Test 53.45@ep40 / Val 61.65@ep30 < P28 55.27/63.40·P31 54.75/63.20** (−1.8/−1.8).
**분석(hinton GPU, `/mnt/HDD2/src/logs/P32_eval_20260706/`)**: **"신호는 맞고 라우팅 실패"** — corr_veto AUROC 양호(event .59/lidar .85)나 drop-modality Δ[img6.2,depth15.6,event~0,lidar~0]로 **event/LiDAR 여전히 미사용(Mode C)**. per-modal competence event/lidar≈0(viz: pred:event/lidar=노이즈). corroboration이 약모달을 up-weight해 P28 self-entropy(down-weight=쓰레기무시)보다 소폭 악화. per-domain spread 3.79(class-transfer 문제, Mode B). 구조적 사망 Bridge/Water/Wall/Other IoU~0. **교훈: signal AUROC ≠ routing 이득, hard selection 필요.**
**다음**: P32-C(PruneMem: modality dropout+hard pruning)로 drop-Δ≈0 직격.

---

### 2026-07-08 — 리포 전면 재구조화 (문서 IA + 코드 모듈화 + configs 재편 + Obsidian 볼트 수리)

**브랜치 `restructure/ia-taxonomy` (develop 기반 15커밋, draft PR). 사용자 승인 설계(Phase A 인벤토리 3종 → B 설계 → C 실행 → D 회의적 검증 PASS).**

- **문서**: `.claude_logs` 평면 번호체계 → 폴더 택소노미(status/models/experiments/det/datasets/research/decisions/infra/issues/meta/archive). 01 분할(current/history-H1/H2, diff 무손실 검증), 폴더별 00_MOC, `experiments/registry.md` 신설(실험↔config↔ckpt↔문서 허브), 00_INDEX에 구번호 매핑표. 루트 README(upstream 것 아카이브 후 교체)·CLAUDE.md·AGENTS.md·.cursorrules(타 프로젝트 잔재 제거) 갱신.
- **코드**: 메가파일 `sam_lora_image_encoder_seg.py`(375KB, 40클래스) → `lora_sam/` 패키지(base/heads/p08~p31/det/legacy + `MODEL_REGISTRY` 41종, `eval()` 제거), `sam_lola_utils.py` → `modules/{moe,fusion,reliability,common}.py`. 구경로 전부 re-export shim으로 무중단 (P9 ep131 ckpt 로드 missing/unexpected 0 + forward 검증). 위생: `.wandb_key` 추적중단(히스토리 purge 별도), val_mm.py 중복 제거, 데드 스크립트 `_archive/oneoff/` 이동.
- **configs**: 데이터셋별 재편(deliver 31/multiaqua 21/eval 39/archive 27, **파일명 불변** — output 매핑 보존), `profiles/` 서버별 경로 참조 + README(신규 명명 규칙: 서버접두어 금지). B200 학습 중 config는 구경로 symlink 보호.
- **Obsidian**: NAS 원본 볼트 수리(번호충돌 46→93·90_jepa→91, alias 14노트로 bare wikilink 해소, MOC 정비, `VAULT_CHANGELOG_2026-07-08.md`) + `scripts/sync_research_vault.sh` 신설로 repo 사본을 생성물화(손편집 금지).
- **데드 outputs**: 18개 디렉토리 ~176G **전량** → `/drone_nas/home/jemo_archive/MemorySAM_dead_outputs_20260708/` 이동 완료(검증 후 원본 삭제, HDD1 ~170G 회수). 이 과정에서 **ISSUE-023**(/mnt/HDD2 ENOSPC = NTFS MFT 레코드 고갈) 발견 → 판별 실험으로 원인 확정 → 아카이브 NAS 소산으로 완화 완료(쓰기 정상화 검증). `outputs/ARCHIVE_MANIFEST.md` 참조.
- **⚠️ 운영 주의**: 원격 서버(B200 P31 seg, jarvis det, bengio det final_full)는 **진행 중 학습 종료 전까지 이 브랜치 pull 금지** (taskboard R3). 병합 후 새 실행부터 config 신경로 사용.

*(분할 시점 2026-07-08 기준, 구 `01_project_status.md` history에는 2026-07-01 이후 날짜의 엔트리가 없었음 — 최신 엔트리 2026-06-24. 이후 이력은 여기에 누적.)*
