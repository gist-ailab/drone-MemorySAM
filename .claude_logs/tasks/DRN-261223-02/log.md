# DRN-261223-02 · DELIVER 단일 패스, DGFusion 학습 기하 — 작업 기록

## 2026-12-23 설정 확인 · config 준비 (세션 "mmsam | manuscript discussion", method)

- monitoring 이 전한 user 질문에 답하려고 공식 저장소의 config 상속 사슬 · 기본값 · 데이터 변환 코드를 읽었다. 결과는 `plan.md` 1절.
- config 2개를 만들었다. 기존 config 와 YAML 로 대조해 바뀐 키가 TRAIN_GEOMETRY · NATIVE_HW · NATIVE_SHORT_SIDES · NATIVE_CROP · SAVE_DIR 뿐임을 확인했다(단일 패스의 기준은 시드 821 단일 패스, 서버 경로 · DDP · 쓰이지 않는 교사 경로는 다르다). 코드는 바꾸지 않았다.
- 확인(로컬 CPU):
  - 실제 DELIVER train 3,983장에서 뽑은 300조각: 네 센서와 라벨이 모두 512×1024, 유효 화소 16개 미만 0개, 1/16 격자에서 유효 칸이 없는 조각 0개, 무시 라벨 평균 8.5%(지금 768 조각 80개는 14.1%).
  - 학습 스크립트 전체(`train_reliadino.py`)를 작은 모델(ViT-B, 조각 128×256, 공유 안내 SGA 켬)로 30 step: 가중치 갱신을 포함해 손실에 nan 없음.
  - ViT-L · 512×1024 · GPU · bf16 은 확인하지 않았다. 같은 크기의 MUSES 학습(DRN-261222-03)은 GPU 에서 돌고 있다.
- 등록: DRN-261223-02(idea). SGA 판은 등록부가 DRN-261222-04 와 중복으로 거부해 등록하지 않았다(`--force` 는 user 동의가 있을 때만).
