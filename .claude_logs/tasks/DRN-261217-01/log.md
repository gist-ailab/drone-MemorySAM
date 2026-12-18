append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-17 | 비교 · 구현 · 검수 · 등록 · 설정(세션 "mmsam \| manuscript discussion", method) | `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCXL_s2_768.yaml` | 아래 2026-12-17 절 |
| 2026-12-17 18:28 | 기동(manager, amphibious-demo GPU0, RTX 5090 단독) | `configs/amphibious-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCXL_s2_768.yaml`(develop b45df84) | 아래 "2026-12-17 기동" 절 |

## 2026-12-17 구현과 검수

- 추가한 옵션(`MODEL.SGA`, `OFFSET_HEAD: per_sensor` + `GUIDE: side` + `PASS: offsets` + 적용 센서 2개 이상에서만): `EXCHANGE: none | guided`, `RES_GATE: none | sensor_softmax`. 분석 토글 `sga_xchg_off` · `sga_gate_off`(`tools/module_ablation.py`), 분석 stash `_last_route` · `_last_gate`.
- 작성 = 코딩 워커(codex2), 설계 · 검수 = 이 세션.
- 확인(모두 CPU)
  - `tools/smoke_sga.py` 전부 통과(기존 시험 + 교환 · 게이트 9항목). 평가 하네스 가드 통과.
  - 기존 설정 10종(단일 패스, 전 센서 공유 안내, 자기 특징 안내, 값 주입, RGB 제외, 고해상 경로 센서 선택, 센서별 머리, 센서별 머리 + 센서 무게, 센서별 머리 + 국소 대비, 그 RGB 제외판)의 state_dict 해시가 변경 전과 같다.
  - 실제 모델(DELIVER ViT-B, 256 크롭)에서 교환 · 게이트 · 둘 다: 켠 직후의 출력이 어댑터 없는 모델과 같다(평가 · 학습 모드 차이 0). 사전 패스가 넘기는 다른 센서의 특징이 어댑터 없는 모델의 탭 특징과 정확히 같고 gradient 가 없다. 분석 토글이 동작하고 복원된다. 게이트의 센서 축 합이 센서 수와 같다. 학습 모드 backward 에서 어댑터의 모든 파라미터가 0 이 아닌 gradient 를 받는다.
  - 이 config 로 만든 MUSES ViT-L 모델의 `[SGA]` 줄과 `total_trainable` 은 plan.md 4절.
  - 실제 학습 스크립트(`train_reliadino.py`, DELIVER ViT-B 256 크롭, 결측 · 손상 입력 단일 패스)의 CPU 루프: 값 교환 팔 50 step(손실 14.27 → 12.69), 세기 게이트 팔 64 step(손실 14.08 → 12.35), 오류 없음. 7분 시간 제한으로 끝냈다.
  - 교환 + 게이트를 함께 켠 모델(무작위 가중치)에서 분석 도구: 측정기가 인코더 호출을 센서 수(4)로 집계하고 누출 · 오프셋 퍼짐 · 변조를 낸다. `tools/module_ablation.py --zero-modals img --toggles sga_off,sga_xchg_off,sga_gate_off,sga_off_img` 가 네 토글을 모두 돈다. 평가 config 로 불러올 때 `missing=0 unexpected=0`.
  - 사전 패스는 교환이 켜져 있고 분석 토글로 끄지 않았을 때만 돈다(`semseg/models/reliadino/model.py` 의 `_encode_all`). 이 조건을 넣은 뒤 위 확인을 모두 다시 돌렸다.
  - GPU 실행은 확인하지 못했다.
- 독립 검수(작성자 · 설계자와 다른 세션: 연구실 계정 Claude Opus 4.8, 변경분 586줄과 호출 경로를 읽기 전용으로 검토, 렌즈 8개 = gradient 결선 · 죽은 분기 · forward 사이 상태 · 인덱스 규약 · config 전달 · 학습/평가 모드와 dtype · DDP/체크포인트 · 분석 도구 상호작용): 운용 전 고칠 결함 없음. 지적 1건(탭이 0개인 config 에서 사전 패스가 `last_taps=None` 으로 죽는다)은 생성자가 SGA 에 탭 4개를 요구하므로(`semseg/models/reliadino/model.py:1166`) 생길 수 없다.
- 알려진 한계: 적용 센서가 정확히 2개면 출처 softmax 의 입력이 1채널이라 그 로짓의 gradient 가 항상 0 이다(이 실험은 4센서라 해당 없음).
- 측정기 `tools/probe_sensor_reliance.py`: 교환 모델은 사전 패스 때문에 인코더 호출이 두 배가 되므로 누출을 본 루프의 호출로 재게 고쳤다. 변조는 머리 출력의 18 ~ 27 채널만 읽는다.

## 2026-12-17 기동 (manager 보고를 이 세션이 검토)

- 배치: amphibious-demo GPU0, 별도 코드 폴더(develop b45df84 = 1b702f3 + amphibious 경로 config). manager 가 올린 파일 6개의 md5 가 이 문서 커밋의 값과 일치한다고 보고했다.
- config 대조(이 세션, 키 단위): amphibious 판은 등록 config 와 `DATASET.ROOT` · `TEST.FILE` · `SAVE_DIR` 세 키만 다르고 `MODEL.SGA` 블록이 같다.
- 기동 확인값(manager 보고, 12-17 18:28 기동): `[SGA] … params=1,860,712 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True exchange=guided res_gate=none`, `total_trainable=75,823,557`, `backbone=vit_large_patch16_dinov3`. plan.md 4절의 기대값과 같다.
- 진행(manager 보고): 오류 없이 epoch 1 의 117/1500, 2.73 it/s(40 epoch 약 6시간), 메모리 19.7GB. 기준 구성(센서별 안내 판)은 drone-demo 에서 다른 작업과 함께 돌며 2.3 it/s 였으므로 속도를 직접 비교할 수 없다.
- 이 세션은 서버 로그를 직접 보지 않았다. 첫 val 통과와 첫 체크포인트(epoch 5)의 `encoder.sga.xchg_gain` 은 manager 가 보내기로 했다.

## 2026-12-17 19:17 조기 점검 (epoch 5, manager 보고를 이 세션이 판독)

- 첫 val 통과: `[Val] epoch:5 mIoU: 66.92 Best: 66.92`(학습기 방식, 768). 오류 · OOM 없음. 같은 epoch 의 비교값은 RGB 제외판(DRN-261215-02)의 67.63 하나뿐이다. 중간 값으로 판정하지 않는다.
- 교환 세기 `encoder.sga.xchg_gain`: epoch 1 끝 [−0.00205, −0.00155, −0.00569, −0.00092] → epoch 5 [0.00067, −0.00172, −0.06342, 0.01086]. 원소는 삽입 지점 순서다(`MODEL.TAPS.LAYERS` = 블록 6 · 12 · 18 · 24 뒤, `semseg/models/reliadino/sga.py` 의 `xchg_gain[k]`). 센서 순서가 아니다.
- 읽기(판정 아님): 값이 0 에서 움직였으므로 gradient 경로는 살아 있다. 크기는 작다. 학습률(`LR` 6e-4, 준비 구간에서는 그 0.1배부터)로 7,500 step 을 한 방향으로 밀었다면 갈 수 있는 거리(0.45 ~ 4.5)에 비해 셋째 지점(블록 18 뒤)이 0.063, 나머지는 0.011 이하다. epoch 5 까지는 교환 경로가 거의 쓰이지 않았다. 셋째 지점만 한 방향(음수)으로 꾸준히 커지고 있다(부호는 뒤의 가중치가 흡수하므로 의미가 없다). 최종 체크포인트의 값과 교환을 끈 토글(`sga_xchg_off`)로 다시 본다.
