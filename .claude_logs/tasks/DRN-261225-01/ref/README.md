# 기준값을 만든 측정 스크립트 사본 (manager 작성, 수정하지 않음)

- `enc_diag.py` · `enc_diag2.py`: LiDAR 단독 + 전용 인코더 모델(DRN-261222-02 L2)의 진단. 원본 NAS `analysis_logs/l2_inject_ablation_20261224/`.
- `enc_diag4.py`: 4센서 + 센서별 인코더 모델(DRN-261224-03)의 진단. 원본 drone-demo `analysis_logs/muses_inj3_20261225/`.
- 이 항목의 도구(`tools/diag_sparse_standalone.py`)는 토큰 라벨 · 유효 차원 · 분류기 설정을 이 스크립트와 같게 맞춘다.
