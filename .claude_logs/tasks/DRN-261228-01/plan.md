판정은 이 파일이 아니라 `lab-plan verdict DRN-261228-01 --analysis .claude_logs/tasks/DRN-261228-01/analysis.md`로 기록한다.

# DRN-261228-01 · LiDAR 의 몫이 들어오는 길 — 고해상 경로 대 주 경로 (학습 없음) — 계획

- 등록: 2026-12-28 21:03, 세션 "mmsam | manuscript discussion"(method). 가설 · 기준 · 기준선의 정본은 `lab-plan show DRN-261228-01`.
- 배경: user 2026-12-28 "지금 필요한건 라이다성능올리게하는 트릭도 트릭이지만 모델적으로 어떻게 피쳐를 넣어야 성능을 올리냐". 12-27 ~ 28 의 학습 넷은 모두 입력 지도 쪽이었다. 모델 쪽 설계의 첫 단계로, 지금 모델에서 LiDAR 특징이 어느 길로 쓰이는지를 학습 없이 잰다.

## 1. 모델에서 LiDAR 가 쓰이는 두 길

| 길 | 들어가는 자리 | 해상도 | 학습되는 것 |
|---|---|---|---|
| 주 경로 | 동결 patch embedding → LoRA 블록 → 탭(블록 6 · 12 · 18 · 24) → 센서 융합 → FPN | stride 16 | 센서별 LoRA, 융합 |
| 고해상 경로(HiRes Adapter) | 센서 원본 지도 → 공유 conv stem → 센서별 1x1 투영의 합. extractor 가 센서별 탭의 합을 읽는다 | stride 4 ~ 32 | stem, 투영, extractor |

- 고해상 경로는 extractor 만 있고 injector 가 없다. conv 쪽 특징은 ViT 토큰으로 돌아가지 않는다(`semseg/models/reliadino/hires_adapter.py` 머리말).
- 새 LiDAR 지도의 이득(+0.85)은 작고 얇은 클래스에 몰려 있다(DRN-261227-02 analysis.md 4절). 고해상 경로가 맡는 영역과 겹친다. 그래서 이득이 어느 길로 들어왔는지부터 가른다.

## 2. 측정

- 체크포인트 둘(같은 시드 20260902): 기준 단일 패스(공식 val 정사각 1536 82.06, LiDAR 를 두 길에서 모두 지우면 81.18), 새 LiDAR 지도 모델(82.87, 81.31).
- 평가 때 `MODEL.HIRES_ADAPTER.MODALS` 에서 센서 하나를 뺀다: lidar(본 측정), event · radar(대조). config 는 `configs/eval/amphibious-…_hiresnolidar.yaml` · `…_hiresnoevent.yaml` · `…_hiresnoradar.yaml`(모델마다 셋, 원본 학습 config 와 이 키 하나만 다름).
- 평가 = 공식 val 250장 정사각 1536(`tools/diag_muses_rect_eval.py --sides 1536 --modes square`), 6회.
- 확인한 것(CPU, 작은 모듈): 센서를 빼도 state_dict 키가 같아 그대로 읽힌다. 뺀 판의 출력은 LiDAR 입력을 바꿔도 변하지 않는다.

## 3. 읽는 법 (정본은 lab-plan)

- 고해상 경로의 LiDAR 몫 = (센서 모두) − (고해상 경로에서 LiDAR 를 뺀 값) − 대조 하락(event · radar 를 뺐을 때 하락의 평균).
- 이 값이 LiDAR 몫(기준 0.88 · 새 지도 1.56)의 1/2 이상이면 "주로 고해상 경로", 1/5 이하이면 "주로 주 경로", 그 사이면 "두 길 모두".
- 대조 하락의 평균이 0.30 이상이면 읽지 않는다.
- 사전 예측(결과 전, 확신 낮음): 하락은 새 지도 모델 0.4 ~ 0.8, 기준 모델 0.1 ~ 0.4, 대조 0.0 ~ 0.2.

## 4. 결과에 따른 다음 설계 (user 확인 뒤에 정한다)

- 주로 고해상 경로: 희소 센서를 conv stem 이 어떻게 받는가가 모델 쪽 질문이 된다. 후보 = stem 앞의 가까운 점 우선 모으기(학습), 센서별 stem, conv 특징을 ViT 토큰으로 돌려보내는 injector.
- 주로 주 경로: patch embedding 이 희소한 점을 토큰으로 만드는 자리가 질문이 된다. 후보 = patch embedding 앞의 토큰화 모듈(가까운 점 우선 가중, 학습).

## 5. 한계

- 평가 때의 개입이다. 학습 때 보지 못한 합이 들어간다. 대조로 보정하지만 정확한 분해는 아니다.
- 고해상 경로에서 빼는 것은 stem 입력과 탭 읽기 둘 다다. 둘을 따로 가르려면 코드가 필요하다.
- 시드 하나의 체크포인트 쌍이다.
