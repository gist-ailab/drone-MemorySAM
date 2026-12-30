# DRN-261230-01 작업 기록

## 2026-12-30 15:01 등록 · 구현 · 검수 (method)

- user 직접 지시("event에도 넓힌 팔 준비해서 돌려줘")로 14:51 에 등록했다(중복 판정 없음).
- 구현: `SparseSplat` 의 센서별 설정을 labcode 워커에 맡겼다(약 6분 30초). 고친 파일은 넷이다: sparse_splat.py, model.py 의 생성 블록, train_reliadino.py 의 로그 블록, 스모크.
- 검수: diff 를 읽었다. 워커가 알린 빈틈(LEARN false + 센서별 설정에서 epoch 로그가 KeyError)을 로그 블록 몇 줄로 직접 고쳤다. 스모크 21항목 ALL PASS(직접 실행), 가드 OK.
- 실제 자료 확인(plan.md 3절): 로더는 event 만 달라지고, 층의 LiDAR 출력은 기존과 같다.
- 사실 정정: 등록할 때 "일반 축소가 event 값을 약 1/10 로 희석"이라고 적었으나, 그것은 antialias 를 켠 임시 측정이었다. 실제 로더(평가 1536)로는 0.098 대 0.125 다. lab-plan 의 문구를 고쳤다(결과 전).
- manager 에게 배치를 요청한다. 기준은 이 팔을 돌린 GPU 와 같은 종류의 "LiDAR 에만 층" 팔이다.
