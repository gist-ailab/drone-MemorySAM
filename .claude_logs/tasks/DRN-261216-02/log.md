append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-16 | 설계 확정 · 구현 · 검수 · 등록 · 설정(세션 "mmsam \| manuscript discussion", method) | `configs/dronedemo-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9sgaPerCL_s2_768.yaml` | 아래 2026-12-16 절 |

## 2026-12-16 설계 확정과 구현

- 계기: user 가 발표 자료 세션에서 낸 변형(공유 구조 + 센서별 안내 + 센서 간 합의)의 설계 확정과 코드를 이 세션에 맡겼다("응 너가하자", "너가 메소드 세션이야 너가 하면 되"). 초안 = inbox `20261216-133414-note-2bcc4bd2`.
- 추가한 옵션(`MODEL.SGA`, 모두 `GUIDE: side` + `PASS: offsets` 에서만): `OFFSET_HEAD: shared | per_sensor`(오프셋 · 변조 머리를 센서마다 따로), `GUIDE_WEIGHTS: false | true`(센서 선택 무게를 머리 입력에 이어 붙임, detach), `GUIDE_CONTRAST: false | true`(센서별 국소 대비를 머리 입력에 이어 붙임, 파라미터 · gradient 없음). 분석용 `stash_guidance` · `_last_om` · `_last_contrast`(평가 모드에서만).
- 측정기 확장: `tools/probe_sensor_reliance.py` 에 센서별 안내의 오프셋 · 변조 평균, 센서 간 오프셋 퍼짐, 안내 반응 행렬(summary.md 4 · 5절).
- 작성 = 코딩 워커(codex2, 세 차례 위임), 검수 = 이 세션. 검수 내용은 plan.md 6절.
- 초안에서 바꾼 두 가지와 근거(측정)는 plan.md 3절: 약한 센서 신호로 센서 선택 무게 대신 국소 대비를 쓴다, 변조의 센서 축 정규화는 넣지 않는다.
- 등록: `lab-plan add` → DRN-261216-02. 중복 확인 키워드: per_sensor, 센서별 오프셋, OFFSET_HEAD, sensor_softmax, 센서 간 합의, 센서별 안내, 변조 정규화, 국소 대비, GUIDE_CONTRAST, 센서별 머리, 신뢰도 입력(유사 항목 없음. `contrast` 는 무관한 기준선 항목 하나만 걸림).
- 확인하지 못한 것: GPU 실행(bf16 autocast 와 변형 합성곱은 CPU 에서만 확인).

## 2026-12-17 기준값의 해상도 불일치 발견 (결과 전)

- manager 보고: 23:16 기동, `[SGA] … params=1,782,308 apply=img,lidar,event,radar offset_head=per_sensor guide_weights=False guide_contrast=True`, `total_trainable=75,745,153`, 오류 없이 진행(05:50 에 epoch 35/40). GPU 에서의 실행이 확인됐다.
- DRN-261216-01(RGB 전용판) 결과를 받아 근거 문서를 썼다(`tasks/DRN-261216-01/analysis.md`). 그 과정에서 전 센서 공유 안내판의 결측 값이 1024, 나머지 판은 1536 에서 잰 값임을 확인했다. 이 항목의 기준값도 영향을 받아 plan.md 정정 절에 같은 해상도 규칙을 적고 `lab-plan edit` 로 남겼다.
- 추가한 도구 옵션: `tools/module_ablation.py --zero-modals <센서 이름>`(고른 센서의 입력을 0 으로 채운 채 base 와 토글을 돌린다). 새 인자를 주지 않으면 출력이 변경 전과 같다(같은 체크포인트로 JSON 대조).

## 2026-12-17 낮: 결과와 판정 제안

- 학습 06:48 완주(40 epoch), 평가 체인 11:11 종료, 반대 해상도의 결측 표 12:02 종료(manager). 결과 파일은 drone-demo `analysis_logs/muses_sgaPerCL_s2_20261216/`.
- 이 세션이 서버의 chain.log 와 두 summary.csv 를 읽기 전용으로 직접 읽어 값을 옮겼다(전체 표는 sonnet 조회 에이전트가 가져왔고 핵심 값은 직접 대조).
- 사전 반증 조건 둘에 두 해상도 모두 해당한다. 판정 제안 = 기각. 근거 `analysis.md`.
