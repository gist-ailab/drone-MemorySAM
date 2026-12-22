#!/usr/bin/env bash
set -u
repo=$1
cfg=$2
post=${3:-}
python_bin=$4
job_dir=$5
mkdir -p "$job_dir"
printf 'RUNNING\n' > "$job_dir/state"
if ! cd "$repo"; then
  printf 'DONE 1\n' > "$job_dir/state"
  exit 1
fi
"$python_bin" -u train_reliadino.py --cfg "$cfg" > "$job_dir/train.log" 2>&1
rc=$?
# Read the YAML value without importing project packages. The hub passes the expanded SAVE_DIR.
save_dir=${6:-}
if [[ -n "$save_dir" ]]; then
  ckpt=$(find "$save_dir" -type f -name '*_top1_checkpoint.pth' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)
else
  ckpt=''
fi
if [[ -n "$ckpt" ]]; then
  md5sum "$ckpt" > "$job_dir/top1.md5"
fi
if [[ -n "$post" && -f "scripts/labq/post/$post.sh" ]]; then
  bash "scripts/labq/post/$post.sh" "$repo" "$cfg" "$ckpt" "$job_dir" >> "$job_dir/train.log" 2>&1 || rc=$?
fi
printf 'DONE %s\n' "$rc" > "$job_dir/state"
exit "$rc"
