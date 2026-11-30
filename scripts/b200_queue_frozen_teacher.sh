#!/bin/bash
# [DRN-261130-05] elice-b200 대기 레인: 빈 GPU 가 나고, 그 GPU 를 기다리는 다른 레인(lane_teacher_student.sh)이 없을 때만 잡아 학습을 시작한다.
# 사용: bash q_frozen.sh <student_cfg> <이름>      (tmux 창 안에서 실행)
# 빈 GPU 기준: memory.used <= 2000 MiB, util <= 10 %, 그 GPU 에 1 GiB 넘는 compute app 0개. 30초 뒤 재확인.
set -u
B=/home/hyunjincho/jemo_maeng/src/Project/Drone/frozenT_20261130
R=$B/repo; PY=/home/hyunjincho/miniconda3/envs/MMSS_SAM/bin/python
CFG=$1; NAME=$2; LD=$B/lanes/$NAME; LK=$B/locks; mkdir -p $LD $LK
T=$($PY -c "import yaml,sys;q=yaml.safe_load(open(sys.argv[1]))['TRAIN']['QAF'];print((q.get('SELF_TEACHER') or {}).get('FROZEN_CKPT') or q.get('TEACHER_CKPT') or '')" $R/$CFG)   # 동결 교사(단일 패스) 또는 두 패스 교사
log(){ echo "$(date '+%F %T') $*" >> $LD/queue.log; }
[ -f "$T" ] || { log "교사 체크포인트 없음: $T — 중단"; exit 1; }
isfree(){ local g=$1 m u id n
  m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
  u=$(nvidia-smi -i $g --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 1
  id=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader)
  n=$(nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv,noheader,nounits | awk -F', ' -v u="$id" '$1==u && $2>1024' | wc -l)
  [ "$m" -le 2000 ] && [ "$u" -le 10 ] && [ "$n" -eq 0 ]; }
# 다른 레인이 이 GPU 를 쓰거나 기다리는가: /proc/<pid>/cmdline 의 인자(스크립트 뒤 4번째 = GPU)를 직접 읽는다.
claimed(){ local g=$1 p a i
  for p in /proc/[0-9]*; do
    mapfile -d '' -t a < $p/cmdline 2>/dev/null || continue
    for i in "${!a[@]}"; do
      case "${a[$i]}" in */lane_teacher_student.sh) [ "${a[$((i+4))]:-}" = "$g" ] && return 0;; esac
    done
  done; return 1; }
log "queue start cfg=$CFG teacher=$T"
while :; do
  for g in 0 1 2 3 4 5 6 7; do
    isfree $g || continue
    claimed $g && continue
    mkdir $LK/gpu$g 2>/dev/null || continue
    sleep 30
    if isfree $g && ! claimed $g; then
      log "GPU $g 확보 — 레인 시작"
      bash $B/lane_teacher_student.sh $R $PY '' $g - $T $R/$CFG $LD; rc=$?
      rmdir $LK/gpu$g; log "lane rc=$rc"; exit $rc
    fi
    rmdir $LK/gpu$g
  done
  sleep 180
done
