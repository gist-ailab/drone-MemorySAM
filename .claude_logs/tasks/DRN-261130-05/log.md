# DRN-261130-05 · 단일 패스 + 동결 교사 증류 (DELIVER 2시드)

등록: 2026-11-30, user 직접 지시("등록해줘. b200에다가 대기걸어서"), analysis 세션이 등록·대기 배치.
가설·기준·기준선의 정본은 `lab-plan show DRN-261130-05`.

## 무엇을 보는 실험인가
논문 모델(두 패스 + 동결 교사 E1)의 증류가 효과가 없던 이유로 "교사(E1, test 55.97)가 학생(57~59)보다 약하다"가 가장 유력했다.
학습이 끝난 단일 패스 모델(s821, test 59.56)을 clean 뷰 동결 교사로 써서, 약하지 않은 교사의 증류가 단일 패스 위에 이득을 주는지 본다.

## 바꾼 변수 하나
`TRAIN.QAF.SELF_TEACHER.FROZEN_CKPT`(신규, 기본 '' = EMA 자기 교사 그대로).
같은 날 등록된 DRN-261130-01(단일 패스 + EMA 자기 교사, KD_W 0.5·KD_T 2·FEAT_W 1·GATE_CORRECT true·배치 8)에서 교사 출처만 바꿨다.

## 코드 (develop 32ce587)
- `semseg/models/reliadino/p46.py` `EMATeacher.load_frozen`: 학습 파라미터·버퍼만 싣고 갱신을 끈다. 학습 파라미터 누락·크기 불일치는 중단.
- `train_reliadino.py`: `SELF_TEACHER.FROZEN_CKPT` 읽어 `load_frozen` 호출, 로그 `[QAF-ST] FROZEN teacher 로드`.
- `tools/smoke_qaf_frozen_teacher.py`: CPU 스모크(허브·B200 통과). 기존 `tools/smoke_qaf_selfteacher.py` ALL PASS.
- config: `configs/b200-deliver_rgbdel_P46_c3only_seed2026{0821,0902}_screen40_A2L9frozenteacher_bs8_1gpu.yaml`
  (원본 대비 yaml 차이 = SAVE_DIR, FROZEN_CKPT 두 키).

## 사전 확인 (elice-b200 CPU, 실제 학생 config + 교사 체크포인트)
`loaded_params=720/720 buffers=3 equal_to_ckpt=720/720 differ_from_student=714/720 frozen_after_update=True shared_frozen=318 ckpt_keys_unused=0`
교사 체크포인트: NAS `ckpts/yeon_deliver_rgbdel_P46_c3only_seed20260821_screen40_A2L9singlepass_20261117/epoch40_68.75_top1_checkpoint.pth`
→ B200 `/home/hyunjincho/jemo_maeng/teacher/L9singlepass_s821_epoch40_68.75.pth`, md5 89c84b7bda60955908c8aa0bc956c64e (양쪽 일치).

## 배치 (elice-b200, 2026-11-30 19:35)
- 트리: `/home/hyunjincho/jemo_maeng/src/Project/Drone/frozenT_20261130/repo` (manager 실행 트리 `resume_20261130/repo`의 사본 + 위 코드·config, 원 트리는 건드리지 않음).
- tmux `jemo` 창 `ft5_s821`, `ft5_s902` = `frozenT_20261130/q_frozen.sh`(repo 사본: `scripts/b200_queue_frozen_teacher.sh`).
  빈 GPU(≤2000 MiB·util ≤10 %·1 GiB 넘는 앱 0개, 30초 뒤 재확인)이고 그 GPU 에 다른 레인(`lane_teacher_student.sh`)이 걸려 있지 않을 때만 잡는다.
- 기동 시점 상태: 8장 모두 사용 중(0·1·6·7 = manager 레인 실행·대기, 2~5 = 다른 사용자). 학습은 아직 시작되지 않았다.
- 로그: `frozenT_20261130/lanes/ft_s{821,902}/{queue.log,lane.log}`, 학습 로그 `frozenT_20261130/repo/logs/`.

## 남은 것
- 학습 시작 뒤 첫 1분 로그에서 `[QAF-ST] FROZEN teacher 로드 … params 720/720` 과 `[QAF-ST] first step` 값을 확인한다.
- 완주 뒤 평가 묶음(legal v2 test·val clean, EMM15 test·val)과 같은 시드·배치 8 단일 패스·EMA 자기 교사와의 대조.
- 주의: s821 학생은 교사와 시드가 같다.
