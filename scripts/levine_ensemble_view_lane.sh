#!/bin/bash
# [inbox 20261201-223927-request-72651ae3] levine: 단일 패스(배치 1) 세 시드의 앙상블·센서 뷰 합의 추론 측정. tmux 창 안에서 실행.
# 빈 GPU(메모리 <= 2000 MiB, util <= 10 %, 1 GiB 넘는 앱 0개)가 5분 간격 2회 연속 비어 있을 때만 잡는다(manager 평가 사슬이 먼저 잡게 양보).
set -u
R=/SSDc/jemo_maeng/src/Project/Drone24/detection/dms-fill-20261111d
PY=/SSDc/jemo_maeng/venvs/dms/bin/python
K=/home/jemo_maeng/ckpt/l9
O=/home/jemo_maeng/analysis_logs/ensview_20261201
CFG=configs/eval/a2_eval1024_levine.yaml
mkdir -p $O; L=$O/lane.log; cd $R || exit 1
log(){ echo "$(date '+%F %T') $*" >> $L; }
isfree(){ local g=$1 m u id n
  m=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
  u=$(nvidia-smi -i $g --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 1
  id=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader)
  n=$(nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv,noheader,nounits | awk -F', ' -v u="$id" '$1==u && $2>1024' | wc -l)
  [ "$m" -le 2000 ] && [ "$u" -le 10 ] && [ "$n" -eq 0 ]; }
pick(){ while :; do for g in 0 1 2 3 4 5 6 7; do isfree $g || continue; sleep 300; isfree $g && { echo $g; return; }; done; sleep 120; done; }
export PYTHONPATH=$R:$R/semseg/models/sam2 HF_HUB_OFFLINE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
log "queue start"
G=$(pick); export CUDA_VISIBLE_DEVICES=$G; log "GPU $G 확보 — 1·2번(test) 시작"
$PY tools/ensemble_view_eval.py --cfg $CFG --split test --out $O/test3 \
  --model_paths $K/L9_s821_epoch40_68.75.pth $K/L9_s902_epoch40_68.18.pth $K/L9_s903_epoch40_69.1.pth --names s821 s902 s903 \
  --views full loo --consensus full_loo=full,loo > $O/test3.log 2>&1; log "test3 rc=$? $(grep -a '^single/.*/full:\|^ens/full:' $O/test3.log | tr '\n' ' ')"
log "3번(train 표본 1000장, s821) 시작"
$PY tools/ensemble_view_eval.py --cfg $CFG --split train --subset_num 1000 --out $O/train_s821 \
  --model_paths $K/L9_s821_epoch40_68.75.pth --names s821 --views full loo > $O/train_s821.log 2>&1; log "train rc=$? $(grep -a '^single/' $O/train_s821.log | tr '\n' ' ')"
log LANE_DONE
