# DRN-261222-03 · 04 · MUSES DGFusion 기하 두 런 — 작업 기록

## 2026-12-22 등록 · 구현 · 검수 (세션 "mmsam | manuscript discussion", method)

- 요청 수신(method 수신함 `20261222-170603-request-17e51855`, claim). 등록: DRN-261222-03 (가), DRN-261222-04 (나). 겹치는 과거: DRN-261012-01(DELIVER 고해상 학습 [1, 3] test −1.24 기각), DRN-260926-119 · 120(DELIVER 1024 학습 폐기). DELIVER 는 이미 원본 대비 0.37 ~ 1.47배였고 MUSES 는 0.20 ~ 0.80배라 조건이 다르다.
- 구현 위임: `llm-route run`(지시문 `/home/jemo/.claude/jobs/f00bac8d/tmp/sparse_enc/spec_geo.md`). 이번에도 작성 뒤 `RuntimeError` 로 끝나, 작업 사본(`~/.local/state/llm-route/worktrees/port-matchteacher-muses-mcubes-20261222-171111-ca9d2bf0`)의 staged 변경 6개 파일을 patch 로 회수했다(md5 a99da2c174144fcbc1d108d5611ccfd4).
- 검수(이 세션이 직접 실행):
  - `tools/smoke_native_geometry.py` G1 ~ G7 ALL PASS(기본 square 경로가 바꾸기 전 알고리즘과 같음, 채움 되돌림 정확성과 채움 아닌 값 거부, 짧은 변 512 · 1024 · 2048 의 출력 크기와 채움, 재현성, 옵션 오류, 직사각 입력 학습, config 키 대조). `tools/smoke_sparse_inject.py` ALL PASS, 평가 하네스 가드 OK.
  - 실제 MUSES train 12장: native_crop 출력이 네 센서 모두 (3, 512, 1024), 라벨 (512, 1024). 조각 안 라벨 255 비율 평균 20.7%(지금 square 47.7%). 표본당 로딩 + 변환 0.54초(지금 1.13초).
  - ViT-L 4센서 (가) 모델: 실제 512×1024 표본으로 학습 모드 forward · backward 유한(CPU 98초), 학습 파라미터 73,962,845(기존 단일 패스와 같음).
  - ViT-L 4센서 (나) 모델(공유 안내 SGA, `[SGA] guide=side pass=offsets placement=inblock dim=32 struct_dim=128 params=1,377,632`): 같은 표본으로 학습 모드 forward · backward 유한(CPU 103초, 최대 상주 메모리 21GB), 학습 파라미터 75,340,477. 첫 시도는 (가) 뒤 (나) 단계에서 도구 시간 제한으로 끊겨(SIGTERM) 따로 다시 돌렸다.
- user 직접 기동 동의(이 세션): "응 amphibious 에서 단일 패스부터 기동 요청해줘". 두 항목을 queued 로 바꿨다.
- 코드 · config 는 develop d0093d0(허브 반영). `lab-plan edit` 로 두 항목에 config 를 붙였다.
- 기동 요청: manager 수신함 `20261222-172343-launch_request-20f0b9fc` + "MMSAM | monitoring" 에 SendMessage. 순서 = amphibious-demo 에서 (가) → (나). 예상(monitoring 추정): (가) 20:30 무렵 시작 → 12-23 02 ~ 04시 끝, (나) → 12-23 08 ~ 13시 끝. 평가 묶음에 마지막 epoch 체크포인트의 공식 val 1536(보조)을 넣었다.

## 2026-12-23 04시 (가) 재기동 런의 `Loss nan` 표시 확인 (method)

- 첫 기동(12-22 22:11)은 유효 라벨이 0 인 조각 때문에 가중치가 nan 이 됐고 manager 가 고쳐(a923103) 02:53 에 다시 띄웠다. 이 세션의 검수는 학습 한 step 만 봐서 이 결함을 놓쳤다.
- 재기동 런도 epoch 3 · 8 · 9 의 진행 표시에 `Loss nan` 이 나온다. 이번 것은 표시만의 문제다.
  - 원인: 라우터 손실은 라벨을 32×64 격자로 줄여(nearest) 계산한다(`model.py:2439`). 원래 해상도에 유효 화소가 16개 넘게 있어도 격자에는 0개일 수 있고(재현: 320개 → 0칸), 그때 cross_entropy 평균이 0/0 이 된다.
  - 영향 없음: 모든 라벨이 무시되면 값은 nan 이지만 grad 는 0 이라 다른 손실의 grad 와 같다(CPU 확인). epoch 10 체크포인트의 가중치 1039개 · 옵티마이저 상태 710개에 nan/inf 0개.
- 학습기 val(768): epoch 5 56.05, epoch 10 70.60(같은 시점의 기존 단일 패스 66.02 · 73.73). 768 은 새 학습 기하 밖이라 이 값으로 비교하지 않는다.
- 표시를 고치려면 라우터 라벨이 모두 무시일 때 손실을 0 으로 두면 된다. 도는 런의 코드는 바꾸지 않는다.

## 2026-12-23 12시 (가) 결과 판독과 원인 가르기 (method)

- (가) 완주 · 평가 완료(amphibious-demo 체인 11:32): 공식 val 1536 79.77 · 1024 79.18, 결측 15조합 61.73, val-best = 마지막 epoch. 사전 기각 기준에 해당. `analysis.md` 작성.
- 원인 가르기 1(평가 배율): manager 가 같은 체크포인트를 1824 로 평가 → 78.89. 배율은 원인이 아니다. 1920 은 측정 중.
- 원인 가르기 2(평가 입력의 채움): `tools/diag_muses_rect_eval.py` 를 만들었다(작성 = 코딩 워커 glm, 검수 · 수정 = 이 세션). 워커가 square 방식을 내부 채점으로 잘못 구현해 공식 채점으로 고쳤다. 단일 패스 s2 체크포인트와 실제 val 2장(입력 512, CPU)에서 square 값이 `eval_muses_official.py` 와 클래스별로 같음을 확인했다(최대 차 0.0). GPU 측정은 manager 에 요청.
- (나) DRN-261222-04 는 체인에서 1920 평가 뒤 자동으로 시작한다.

## 2026-12-24 채움 없는 평가 결과 반영 (method)

- manager 가 hinton GPU0 에서 `tools/diag_muses_rect_eval.py` 를 돌렸다. 정사각 값은 공식 도구와 일치했고, 채움을 빼면 (가) 82.58 · 기준 단일 패스 s2 82.25(1536)였다. (가)의 하락이 채움에서 왔다.
- 판정 제안을 "기각"에서 "보류"로 바꿨다. 지표를 바꾸는 결정은 user 에게 올린다. 자세한 것은 `analysis.md` 2-2절.
- (나) 결과는 `tasks/DRN-261222-04/analysis.md`, (다)의 기동과 `Loss nan` 표시 기록은 `tasks/DRN-261223-01/log.md`.
