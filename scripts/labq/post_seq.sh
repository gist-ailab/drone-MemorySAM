#!/bin/bash
# post_seq.sh <labq ID> [먼저 떠야 할 labq ID] [끄기 토글]
# 학습이 끝나면(top1.md5 생성) 평가를 한 번에 하나씩 돌린다. 둘째 인자가 있으면 그 학습이 반복을 시작한 뒤에 시작한다(최대 40분 대기).
# 환경 변수: PY(파이썬) · LIBS(추가 PYTHONPATH) · GPU(번호 또는 UUID. 평가 도구가 --gpu 값으로 CUDA_VISIBLE_DEVICES 를 덮어쓰므로 반드시 이것으로 지정한다)
W=$(cd "$(dirname "$0")/.." && pwd); I=$1; NEXT=$2; TOG=$3; J=$W/labq/jobs/$I; R=$J/repo; O=$W/labq/eval_$I; PY=${PY:-$W/venvs/dms/bin/python}
until [ -s $J/top1.md5 ]; do sleep 20; done
mkdir -p $O; cd $R || exit 1
if [ -n "$NEXT" ] && [ "$NEXT" != - ]; then for k in $(seq 120); do grep -qa 'Epoch \[1/40\]' $W/labq/jobs/$NEXT/train.log 2>/dev/null && break; sleep 20; done; sleep 60; fi
export HF_HUB_OFFLINE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=${LIBS:+$LIBS:}semseg/models/sam2:.
D=$(ls -d outputs/ReliaDINO/*/*/ | head -1); C=$(for c in configs/*-*_768.yaml; do s=$(sed -n "s/^SAVE_DIR *: *'\([^']*\)'.*/\1/p" $c); [ -n "$s" ] && [ "$(realpath -m $s)" = "$(realpath -m $D/..)" ] && echo $c; done | head -1)
T=$R/$(ls $D/epoch40_*_top1_checkpoint.pth $D/*_top1_checkpoint.pth 2>/dev/null | head -1)
[ -n "$C" ] && [ -f "$T" ] || { echo "$(date '+%F %T') STOP cfg=$C ckpt=$T ALL_DONE" >> $O/post.log; exit 1; }
echo "$(date '+%F %T') start cfg=$C ckpt=$T md5=$(md5sum $T | cut -c1-32)" >> $O/post.log
# GPU 를 지정했으면 셸에서 먼저 막는다. module_ablation.py 처럼 torch 를 먼저 불러오는 도구는 --gpu 만으로는 0번에 올라간다(2026-12-30 두 번째 사고).
# RUN 은 띄운 프로세스가 지정한 GPU 에 있는지 5분 동안 지켜보고, 다른 GPU 에 있으면 그 프로세스를 끄고 전체를 멈춘다.
WANT=; if [ -n "$GPU" ]; then WANT=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader); [ -n "$WANT" ] || { echo "$(date '+%F %T') STOP GPU 조회 실패 ALL_DONE" >> $O/post.log; exit 1; }; export CUDA_VISIBLE_DEVICES=$WANT; fi
RUN(){ local l=$1 p u k rc; shift; "$@" > $l 2>&1 & p=$!
  if [ -n "$WANT" ]; then for k in $(seq 150); do kill -0 $p 2>/dev/null || break; u=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v p=$p '$2==p{print $1}'); if [ -n "$u" ]; then [ "$u" = "$WANT" ] && break; kill $p; sleep 5; kill -9 $p 2>/dev/null; echo "$(date '+%F %T') STOP 다른 GPU($u)에 올라가 껐음 ALL_DONE" >> $O/post.log; exit 1; fi; sleep 2; done; fi
  wait $p; rc=$?; return $rc; }
E1(){ [ -s $O/sr_$1_$2/summary.csv ] && return; RUN $O/sr_$1_$2.log $PY tools/diag_muses_rect_eval.py --gpu ${GPU:-0} --cfg $C --ckpt $T --dataset-root $W/dset/MUSES --sides $1 --modes $2 --out $O/sr_$1_$2; echo "$(date '+%F %T') $1 $2 rc=$? $(tail -n 1 $O/sr_$1_$2/summary.csv)" >> $O/post.log; }
if [ -n "$GPU" ]; then for k in $(seq 360); do m=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "${m:-99999}" -le 4096 ] && break; [ $((k%30)) = 1 ] && echo "$(date '+%F %T') GPU 사용 중(${m}MiB) — 대기" >> $O/post.log; sleep 20; done; [ "${m:-99999}" -le 4096 ] || { echo "$(date '+%F %T') STOP GPU 가 비지 않음 ALL_DONE" >> $O/post.log; exit 1; }; fi
E1 1536 square
if [ -n "$TOG" ]; then $PY - "$C" "$O/e.yaml" <<'P'
import sys,yaml
d=yaml.safe_load(open(sys.argv[1])); d['EVAL']['IMAGE_SIZE']=[1536,1536]; d.setdefault('TEST',{})['IMAGE_SIZE']=[1536,1536]; yaml.safe_dump(d,open(sys.argv[2],'w'),sort_keys=False)
P
RUN $O/abl.log $PY tools/module_ablation.py --cfg $O/e.yaml --model_path $T --dataset-root $W/dset/MUSES --split val --conditions day,night --max-imgs 250 --toggles $TOG --gpu ${GPU:-0} --out $O/abl; echo "$(date '+%F %T') ABL_DONE rc=$?" >> $O/post.log; fi
s=img,event,radar; EM(){ d=$O/emm_1536/${1//,/+}; [ -s $d/report.json ] && return; RUN $O/emm_${1//,/+}.log $PY tools/muses_robust_eval.py --cfg $C --ckpt $T --gpu ${GPU:-0} --dataset-root $W/dset/MUSES --side 1536 --protocol emm --subset $1 --out $d; echo "$(date '+%F %T') emm $1 rc=$? $($PY -c "import json;print(json.load(open('$d/report.json'))['official_native_1080x1920']['mIoU_present_classes'])" 2>/dev/null)" >> $O/post.log; }
EM $s; E1 1536 rect; E1 1024 square; E1 1024 rect
for s in lidar img img,lidar,radar img,lidar,event event radar; do EM $s; done
echo "$(date '+%F %T') ALL_DONE" >> $O/post.log
