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

