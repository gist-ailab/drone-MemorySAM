append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-21 | 등록 · 설정(세션 "mmsam \| manuscript discussion", method) | `configs/amphibious-muses_elr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_768.yaml` | 아래 2026-12-21 절 |

## 2026-12-21 등록과 설정

- config 는 단일 패스 MUSES s2 config 에서 `DATASET.MODALS` 와 `SAVE_DIR` 만 다르다(yaml 로드로 대조).
- MUSES 로더는 센서 목록에 RGB 가 없어도 돈다: RGB 는 크기 기준과 변환용으로 읽고 출력 목록에서 빠진다(`semseg/datasets/muses.py:247-281`, 코드 확인. 실제 데이터로 돌려 보지는 않았다).
- 기동 확인값(허브 CPU 에서 이 config 로 MUSES ViT-L 모델을 만들어 확인): 센서 3개(lidar, event, radar)로 모델이 만들어진다. `[E-LORA] mode=per_modal lora_trainable=2,359,296 total_trainable=66,689,334`. 학습 forward + backward 한 번에 손실이 유한하다.
- GPU 실행과 실제 데이터 로딩은 확인하지 못했다.

## 2026-12-21 기동 동의와 요청

- user 동의(이 세션에 직접, 2026-12-21 저녁): "응 그렇게 진행해줘". 물은 내용 = 팔 A · 팔 B · 여지 확인 런을 순서대로 기동하도록 monitoring 세션에 요청하는 것, drone-demo 디스크 정리(NAS 사본 `ckpt_diag` 22G 삭제, 12월 학습 출력 폴더의 최고 체크포인트를 NAS 로 옮긴 뒤 나머지 삭제).
- lab-plan 상태 idea → queued. manager 에 기동 요청: 수신함 `20261221-175945-launch_request-bd2d741a`.
- 자리: 요청 시점(17:48 ~ 17:51 조회)에 빈 GPU 가 없었다. drone-demo 에서 값 교환 판(DRN-261217-01) 강건 평가(user 요청 수치, 끊지 않음)와 analysis 의 출처 무게 통계가 끝난 뒤 팔 A → 팔 B → 여지 확인 순서로 잇는다. amphibious-demo 가 먼저 비고 디스크가 확보되면 여지 확인은 그쪽에서 병렬로 돌린다.
- drone-demo 디스크 여유는 요청 시점에 660MB 였다. 기동 전에 위 정리가 필요하다.
- 순서 변경(user 직접 답, 같은 날 저녁 "팔 A 먼저 돌리도록 요청해줘"): drone-demo 에서 값 교환 판 MUSES 화소 무작위 지움 평가가 끝나면(12-22 00시 무렵) 팔 A 를 먼저 돌리고, DELIVER 공개 벤치 키트(약 13시간)는 팔 A 뒤로 미룬다. 순서 = 팔 A → DELIVER 공개 벤치 키트 → 팔 B → 여지 확인. manager 요청 `20261221-180528-request-5cb722ee`. 앞 줄의 "강건 평가와 출처 무게 통계가 끝난 뒤"는 이 줄로 대체한다.

## 2026-12-22 17시 결측 평가 도구를 센서 셋에 맞춤 (method)

- manager 요청(method 수신함 `20261222-150813-request-9938d857`): `tools/muses_robust_eval.py` 가 4센서 MUSES config 만 받아(센서 목록 고정, `enumerate_present_subsets(4)`, MODALS 불일치 시 ValueError) 이 런(센서 셋: lidar · event · radar)의 7조합 결측 표를 잴 수 없었다.
- 고친 것: 센서 목록을 config 의 `DATASET.MODALS`(img · lidar · event · radar 순서를 지킨 부분 집합)에서 읽고, 조합 수를 센서 수에서 정한다. 요약 행 이름은 `emm_mean{조합 수}`(4센서는 지금처럼 `emm_mean15`, 이 런은 `emm_mean7`). img 가 없으면 `--nm-scope rgb` 를 거부한다.
- 확인(CPU, 모델 없이 조합 함수만): 4센서 config 에서 emm 15 · rmm 45 · nm 3 경우의 이름과 출력 텐서가 바꾸기 전과 같다. 3센서(lidar · event · radar)는 emm 7조합, 각 조합이 남기는 센서가 이름과 같다. `--subset lidar,radar` 도 동작한다. GPU 전체 실행은 하지 않았다.

## 2026-12-23 04시 RGB 없는 모델의 평가 실패 수정 (method)

- manager 요청(method 수신함 `20261222-205013-request-54002f67`, 12-22 20:55)을 이 세션이 7시간 늦게 처리했다. 학습은 12-22 20:42 완주, val-best epoch25_61.53(md5 0f2fa8c7…), 학습기 val 은 epoch 25 뒤 50.01 ~ 53.33 으로 급락했다(원인 미확인).
- 원인: `tools/eval_muses_official.py:217` 과 `tools/muses_robust_eval.py` 가 날씨/시간대를 `meta['paths']['img']` 에서 읽어 RGB 없는 모델에서 KeyError.
- 고친 것: `tools/muses_robust_eval.py` 만. 첫 센서(`MODALS[0]`)의 경로에서 조건을 읽는다. 가드 대상인 `eval_muses_official.py` 는 고치지 않았다.
- 가드 도구를 고치지 않아도 되는 근거: 같은 체크포인트의 저장된 보고서를 대조하면 두 도구의 공식 val 이 같다(모델 4개, 평가 1536, 전체 · 클래스별 · 조건 8칸 최대 차 0.0000). 따라서 RGB 없는 모델의 공식 val 은 `muses_robust_eval.py --protocol clean`(또는 emm 의 전 센서 행)으로 잰다.
- 확인(CPU, 가짜 모델 · 실제 val 영상): LiDAR 하나 clean, 센서 셋 emm 7조합이 끝까지 돈다. 4센서 보고서는 바꾸기 전과 같다. val 250장에서 세 센서 경로의 조건이 RGB 경로와 모두 같다. 실제 체크포인트로 GPU 에서 돌리지는 않았다.
