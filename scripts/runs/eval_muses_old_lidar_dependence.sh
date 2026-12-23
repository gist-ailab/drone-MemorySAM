#!/usr/bin/env bash
# 예전 MUSES 4센서 체크포인트 셋이 LiDAR 에 얼마나 기대는지 재는 평가(학습 없음).
#   p47_7x7 = P47-1(LiDAR 점 7x7 최댓값 + 움직임 보정 + event 3x3 지도로 학습), base_s2 · base_s3 = 같은 레시피의 기준 두 시드
#   조합 셋(전 센서 / LiDAR 제거 / LiDAR 만) x 평가 크기 둘(1536 = 논문 기준, 1024 = 학습 · 제출 크기). 이미 끝난 칸은 건너뛴다.
# 사용: GPU=0 MUSES=/SSDb/jemo_maeng/dset/MUSES CKPTS=<체크포인트 폴더> OUT=<결과 폴더> bash scripts/runs/eval_muses_old_lidar_dependence.sh
#   CKPTS 안의 파일 이름과 md5 는 아래 표와 같아야 한다. MUSES 에 projected_to_rgb 와 projected_to_rgb_dgf 의 lidar · event_camera · radar val 이 있어야 한다.
#   DRY=1 이면 명령만 출력한다.
set -uo pipefail
cd "$(dirname "$0")/../.."
: "${GPU:=0}" "${PY:=python}" "${SIDES:=1024 1536}" "${DRY:=}"
: "${MUSES:?MUSES 데이터 폴더}" "${CKPTS:?체크포인트 폴더}" "${OUT:?결과 폴더}"
export PYTHONPATH="semseg/models/sam2:.${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
RUNS=(
  "p47_7x7 f09cbad253a8a6f7fb7fe7e42e6fce93 configs/hpca100-muses_rgbelr_P47_d1_dgfproj_4modal.yaml"
  "base_s2 e1d928c994c8bab88f3492bfc489af66 configs/hpca100-muses_rgbelr_P39_1_rank_4modal_seed2.yaml"
  "base_s3 4c71d2cf348edc52ccf524d7c0819adb configs/jarvis-muses_rgbelr_P39_1_rank_4modal_seed3.yaml"
)
SUBSETS=("all img,lidar,event,radar" "no_lidar img,event,radar" "lidar_only lidar")
fail=0
[ -n "$DRY" ] || mkdir -p "$OUT"
for r in "${RUNS[@]}"; do
  read -r name md5 cfg <<<"$r"
  if [ -z "$DRY" ]; then
    got=$(md5sum "$CKPTS/$name.pth" | cut -d' ' -f1)
    [ "$got" = "$md5" ] || { echo "md5 불일치 $name: $got (기대 $md5)"; fail=1; continue; }
  fi
  for side in $SIDES; do
    for s in "${SUBSETS[@]}"; do
      read -r tag subset <<<"$s"
      out="$OUT/$name/$side/$tag"
      [ -s "$out/report.json" ] && { echo "있음 $out"; continue; }
      cmd=("$PY" tools/muses_robust_eval.py --cfg "$cfg" --ckpt "$CKPTS/$name.pth" --gpu "$GPU" --dataset-root "$MUSES"
           --side "$side" --protocol emm --subset "$subset" --out "$out")
      if [ -n "$DRY" ]; then printf '%q ' "${cmd[@]}"; echo; continue; fi
      echo "$(date +%F_%T) 시작 $name $side $tag"
      "${cmd[@]}" > "$OUT/${name}_${side}_${tag}.log" 2>&1; rc=$?
      echo "$(date +%F_%T) 끝 $name $side $tag rc=$rc"
      [ $rc -eq 0 ] || fail=1
    done
  done
done
[ $fail -eq 0 ] && echo EVAL_DONE || { echo EVAL_FAILED; exit 1; }
