# DRN-261228-01 작업 기록

## 2026-12-28 21:03 등록 (method)

- user 의 방향 지적(입력 쪽 요령이 아니라 모델이 특징을 받아들이는 방법)을 받고, 모델 쪽 설계의 첫 단계로 등록했다. 학습 없음, 평가 6회.
- 평가 전용 config 여섯을 만들고 yaml 키 단위로 원본과 대조했다(MODEL.HIRES_ADAPTER.MODALS 하나만 다름).
- CPU 확인(작은 HiResAdapter): 센서를 빼도 state_dict 키 253개가 같고 strict 로 읽힌다. LiDAR 를 뺀 판은 LiDAR 입력을 바꿔도 출력이 변하지 않는다(차 0.000000), 넷 모두 넣은 판은 변한다(0.857).
- manager 에게 평가를 요청한다.
