# DRN-261130-06 · 논문 모델(두 패스)에서 교사만 교체 → 열화로 학습한 고해상 멀티모달 교사 (DELIVER 2시드)

등록: 2026-11-30, user 직접 지시("단일패스가 아니라 two 패스를 해야 논문 모델 구조를 유지하면서 성능 향상", "응 교체로 하자").
DRN-261130-05(단일 패스 + 동결 교사)를 대체한다(05 는 학습 시작 전 철회, 산출물 없음).
가설·기준·기준선의 정본은 `lab-plan show DRN-261130-06`.

## 무엇을 보는 실험인가
논문 모델의 증류가 효과가 없던 이유로 "교사(E1, test 55.97)가 학생(57~59)보다 약하다"가 가장 유력했다.
두 패스 구조와 손실은 그대로 두고, 교사만 열화로 학습한 단일 패스 모델(s821, test 59.56)로 바꿔 논문 모델이 개선되는지 본다.

## 바꾼 변수
논문 모델 config 대비 yaml 차이(스크립트로 대조): `TRAIN.QAF.TEACHER_CKPT`, `TEACHER_CFG`, `TEACHER_HIRES true` + 부수(SAVE_DIR, DATASET.ROOT, TEST.FILE, DDP false).
코드 변경 없음(T1 때 넣은 교사 키 사용).
- config: `configs/b200-deliver_rgbdel_P46_c3only_seed2026{0821,0902}_screen40_A2T2singlepassteacher_1gpu.yaml`
- 교사 config: `configs/jarvis-deliver_rgbdel_P46_c3only_seed20260821_screen40_A2L9singlepass.yaml`

## 사전 확인 (elice-b200 CPU, 학습 스크립트와 같은 경로로 교사 생성·로드)
`pass_plan(degrade_main, extra_pass, teacher)=(False, True, True) clean_pass=True kd_w=0.5 kd_t=2.0 teacher_hires=True teacher_qaf=False missing=0 unexpected=0 epoch=40`
교사 체크포인트 B200 `/home/hyunjincho/jemo_maeng/teacher/L9singlepass_s821_epoch40_68.75.pth`, md5 89c84b7bda60955908c8aa0bc956c64e (NAS 원본과 일치).

## 배치 (elice-b200, 2026-11-30 19:52)
- 트리: `/home/hyunjincho/jemo_maeng/src/Project/Drone/frozenT_20261130/repo`(manager 실행 트리의 사본, 원 트리는 건드리지 않음).
- tmux `jemo` 창 `tp6_s821`, `tp6_s902` = `frozenT_20261130/q_frozen.sh`(repo: `scripts/b200_queue_frozen_teacher.sh`).
  빈 GPU 이고 그 GPU 에 다른 레인이 걸려 있지 않을 때만 잡는다.
- 기동 시점: 8장 모두 사용 중. 학습은 아직 시작되지 않았다.
- 로그: `frozenT_20261130/lanes/tp_s{821,902}/{queue.log,lane.log}`, 학습 로그 `frozenT_20261130/repo/logs/`.

## 남은 것
- 학습 시작 뒤 로그의 `[QAF-T] teacher cfg 바탕 = TEACHER_CFG …` 와 `missing=0 unexpected=0`, 첫 epoch 의 `kd=` 값 확인.
- 완주 뒤 평가 묶음(legal v2 test·val clean, EMM15 test·val), 같은 시드 논문 모델·단일 패스와 대조.
- 주의: 배치 1·GPU 1장이라 런당 3~4일 추정(미실측). s821 학생은 교사와 시드가 같다.
