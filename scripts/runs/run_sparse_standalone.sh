#!/usr/bin/env bash
# [DRN-261225-01] 희소 센서 전용 인코더를 따로 학습해 확인하는 진단: 단독 학습 7개 → 측정 셋.
#   팔: A = 지금 인코더를 단독 학습 · A_rand = 인코더를 무작위 초기값으로 고정(대조) · B = ConvNeXt-T 앞 3단 무작위 초기화 · C = B + DINOv3 ConvNeXt-T 사전학습.
#   측정: diag = 유효 차원 · 토큰 구분력 · 블록 24 토큰에 붙였을 때(M1 · M2 · M4), stack4 = 4센서 예측에 덧붙여 다시 읽기(M5), stackL = LiDAR 단독 DINOv3 예측에 덧붙여 다시 읽기(M6).
#         ref4 = 학습 없이 먼저 잴 수 있는 참고값: 4센서 예측에 LiDAR 단독 DINOv3 모델의 예측(과 SP2_CKPT 가 있으면 같은 구조 다른 시드의 예측)을 덧붙여 다시 읽기.
# 사용: GPU=0 MUSES=<MUSES 폴더> OUT=<결과 폴더> SP_CKPT=<4센서 단일 패스 s2 체크포인트> L2_CKPT=<LiDAR 단독 + 전용 인코더(L2) 체크포인트> \
#       bash scripts/runs/run_sparse_standalone.sh [preflight|ref4|train|diag|stack4|stackL|reread|all]
#   preflight = 본 실행 전에 도구 넷을 작은 크기로 끝까지 돌려 보는 확인(수 분, all 에 포함되지 않음). 결과는 $OUT/preflight/ 에만 쓴다.
#   ref4 · stack4 · stackL 은 모은 화소 자료를 각각 $OUT/{ref4,stack4,stackL}_dump.npz 에도 남긴다(읽기만 다시 돌릴 수 있게).
#   reread = 모델 없이 CPU 로 그 npz 를 다시 읽는다: REREAD_DUMP=<자료 npz> REREAD_OUT=<결과 json> (MUSES · OUT 불필요). 겹·대조·읽기 방식은 STACK_ARGS 로 바꾼다.
#   STACK_ARGS="..." 는 다시 읽기 도구(ref4 · stack4 · stackL · reread)에 그대로 덧붙는 인자다(예: STACK_ARGS="--fold-by rec --null other_rec --readers wsel,mix,mixc" 또는 "--gather-only").
#   SP2_CKPT=<4센서 단일 패스 다른 시드(s3) 체크포인트> 는 선택이다(같은 정보를 가진 다른 모델을 붙였을 때의 이득 = 앙상블 효과의 참고값).
#   PAR=2 면 학습을 두 개씩 함께 돌린다(모델이 작아 한 GPU 에 여러 개가 들어간다). DRY=1 이면 명령만 출력한다. 끝난 단계는 건너뛴다.
#   팔 C 는 HF 캐시에 timm/convnext_tiny.dinov3_lvd1689m 이 있어야 한다(없으면 그 팔만 실패로 남기고 나머지는 진행).
set -uo pipefail
cd "$(dirname "$0")/../.."
STAGE="${1:-all}"
: "${GPU:=0}" "${PY:=python}" "${PAR:=1}" "${DRY:=}" "${EPOCHS:=40}" "${WORKERS:=8}"
[ "$STAGE" = reread ] || : "${MUSES:?MUSES 데이터 폴더}" "${OUT:?결과 폴더}"
: "${CFG_L:=configs/amphibious-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSR_s2_768.yaml}"       # 데이터 설정만 읽는다(LiDAR 단독, 값 보존 축소)
: "${L2_CFG:=configs/hinton-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSRinj_s2_768.yaml}"      # LiDAR 단독 DINOv3 모델(DRN-261222-02 L2)
: "${SP_CFG:=configs/amphibious-muses_rgbelr_P39_1_physaugoff_taps_screen40_A2L9singlepass_s2_768.yaml}"  # 4센서 단일 패스 s2(DRN-261128-03)
: "${SP_MD5:=5ce5e3c79a5269d84447bf360cdc57f7}" "${L2_MD5:=9bece11fb7eddabdcf96d1ddd998d622}" "${L2_CKPT:=}" "${SP_CKPT:=}" "${SP2_CKPT:=}"
export PYTHONPATH="semseg/models/sam2:.${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" CUDA_VISIBLE_DEVICES="$GPU"
RUNS=("A 20260902" "A 20260821" "A_rand 20260902" "B 20260902" "B 20260821" "C 20260902" "C 20260821")
fail=0
say() { echo "$(date '+%F %T') $*"; }
run() {  # run <로그> <명령...>
  local log="$1"; shift
  if [ -n "$DRY" ]; then printf '%q ' "$@"; echo " > $log"; return 0; fi
  "$@" > "$log" 2>&1
}
extras() {  # 학습이 끝난 단독 모델을 "<앞말><이름>=<뒷말><경로>" 꼴로 나열
  local pre="$1" mid="$2" r arm seed d
  for r in "${RUNS[@]}"; do
    read -r arm seed <<<"$r"; d="$OUT/train/${arm}_s${seed}"
    if [ -n "$DRY" ] || [ -s "$d/last.pth" ]; then printf '%s\n' "$pre" "${arm}_s${seed}=${mid}${d}/last.pth"; fi
  done
}
[ -n "$DRY" ] || [ "$STAGE" = reread ] || mkdir -p "$OUT/train"
chk() {  # chk <파일> <기대 md5> <이름>
  [ -n "$DRY" ] && return 0
  local got; got=$(md5sum "$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] || { say "$3 md5 불일치: $got (기대 $2)"; return 1; }
}

if [ "$STAGE" = preflight ]; then
  P="$OUT/preflight"; [ -n "$DRY" ] || mkdir -p "$P"
  run "$P/C.log" "$PY" -c "from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg as S; S('C')" || { fail=1; say "팔 C 사전학습 가중치 확인 실패: $P/C.log"; }
  for arm in A B; do
    run "$P/train_$arm.log" "$PY" tools/train_sparse_standalone.py --cfg "$CFG_L" --arm "$arm" --epochs 1 --limit-train 64 --limit-val 8 \
        --workers 4 --dataset-root "$MUSES" --out "$P/$arm" || fail=1
  done
  L=(); [ -n "$L2_CKPT" ] && L=(--lidar-cfg "$L2_CFG" --lidar-ckpt "$L2_CKPT")
  run "$P/diag.log" "$PY" tools/diag_sparse_standalone.py --standalone "A=$P/A/last.pth" --standalone "B=$P/B/last.pth" "${L[@]}" \
      --root "$MUSES" --n-train 8 --n-val 8 --probe-steps 100 --probe-seeds 1 --out "$P/diag.json" || fail=1
  if [ -n "$SP_CKPT" ]; then
    R=(); [ -n "$L2_CKPT" ] && R=(--extra "lidar_dinov3=reliadino:${L2_CFG}:${L2_CKPT}:sparse_off")
    run "$P/stack.log" "$PY" tools/stack_complement.py --base-cfg "$SP_CFG" --base-ckpt "$SP_CKPT" "${R[@]}" \
        --extra "A=standalone:$P/A/last.pth" --extra "B=standalone:$P/B/last.pth" \
        --root "$MUSES" --limit 16 --folds 2 --seeds 1 --steps 200 --out "$P/stack.json" || fail=1
  else say "SP_CKPT 가 없어 stack 확인을 건너뜀"; fail=1
  fi
  say "PREFLIGHT_DONE fail=$fail"
  exit $fail
fi

if [ "$STAGE" = ref4 ] || [ "$STAGE" = all ]; then
  if [ -s "$OUT/stack_4sensor_ref.json" ]; then say "있음 $OUT/stack_4sensor_ref.json"
  elif [ -z "$SP_CKPT" ] || [ -z "$L2_CKPT" ]; then say "SP_CKPT · L2_CKPT 가 없어 ref4 를 건너뜀"; fail=1
  elif chk "$SP_CKPT" "$SP_MD5" SP_CKPT && chk "$L2_CKPT" "$L2_MD5" L2_CKPT; then
    R=(--extra "lidar_dinov3=reliadino:${L2_CFG}:${L2_CKPT}:sparse_off")
    [ -n "$SP2_CKPT" ] && R+=(--extra "fused_other_seed=reliadino:${SP_CFG}:${SP2_CKPT}")
    say "ref4 시작"
    run "$OUT/stack_4sensor_ref.log" "$PY" tools/stack_complement.py --base-cfg "$SP_CFG" --base-ckpt "$SP_CKPT" "${R[@]}" \
        --root "$MUSES" --out "$OUT/stack_4sensor_ref.json" --dump "$OUT/ref4_dump.npz" ${STACK_ARGS:-} || fail=1
    say "ref4 끝"
  else fail=1
  fi
fi

if [ "$STAGE" = train ] || [ "$STAGE" = all ]; then
  c_ok=1
  if [ -z "$DRY" ]; then
    "$PY" -c "from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg as S; S('C')" > "$OUT/preflight_C.log" 2>&1 \
      && grep -q "fingerprint OK" "$OUT/preflight_C.log" || { c_ok=0; fail=1; say "팔 C 사전학습 가중치 확인 실패: $OUT/preflight_C.log"; }
  fi
  n=0
  for r in "${RUNS[@]}"; do
    read -r arm seed <<<"$r"; d="$OUT/train/${arm}_s${seed}"
    [ -s "$d/metrics.json" ] && [ -s "$d/last.pth" ] && { say "있음 $d"; continue; }
    [ "$arm" = C ] && [ "$c_ok" = 0 ] && continue
    say "학습 시작 ${arm}_s${seed}"
    ( run "$OUT/train/${arm}_s${seed}.log" "$PY" tools/train_sparse_standalone.py --cfg "$CFG_L" --arm "$arm" --seed "$seed" \
        --epochs "$EPOCHS" --workers "$WORKERS" --dataset-root "$MUSES" --out "$d"; rc=$?
      say "학습 끝 ${arm}_s${seed} rc=$rc $( [ -n "$DRY" ] || grep -a '\[FINAL\]' "$OUT/train/${arm}_s${seed}.log" | tail -n 1)"; exit $rc ) &
    n=$((n + 1))
    if [ "$n" -ge "$PAR" ]; then wait -n || fail=1; n=$((n - 1)); fi
  done
  while [ "$n" -gt 0 ]; do wait -n || fail=1; n=$((n - 1)); done
fi

if [ "$STAGE" = diag ] || [ "$STAGE" = all ]; then
  if [ -s "$OUT/diag.json" ]; then say "있음 $OUT/diag.json"; else
    mapfile -t E < <(extras --standalone "")
    L=(); [ -n "$L2_CKPT" ] && L=(--lidar-cfg "$L2_CFG" --lidar-ckpt "$L2_CKPT")
    say "diag 시작(단독 모델 $(( ${#E[@]} / 2 ))개)"
    run "$OUT/diag.log" "$PY" tools/diag_sparse_standalone.py "${E[@]}" "${L[@]}" --root "$MUSES" --out "$OUT/diag.json" || fail=1
    say "diag 끝"
  fi
fi

if [ "$STAGE" = stack4 ] || [ "$STAGE" = all ]; then
  if [ -s "$OUT/stack_4sensor.json" ]; then say "있음 $OUT/stack_4sensor.json"
  elif [ -z "$SP_CKPT" ]; then say "SP_CKPT 가 없어 stack4 를 건너뜀"; fail=1
  elif chk "$SP_CKPT" "$SP_MD5" SP_CKPT; then
    mapfile -t E < <(extras --extra "standalone:")
    say "stack4 시작"
    run "$OUT/stack_4sensor.log" "$PY" tools/stack_complement.py --base-cfg "$SP_CFG" --base-ckpt "$SP_CKPT" "${E[@]}" \
        --root "$MUSES" --out "$OUT/stack_4sensor.json" --dump "$OUT/stack4_dump.npz" ${STACK_ARGS:-} || fail=1
    say "stack4 끝"
  else fail=1
  fi
fi

if [ "$STAGE" = stackL ] || [ "$STAGE" = all ]; then
  if [ -s "$OUT/stack_lidar.json" ]; then say "있음 $OUT/stack_lidar.json"
  elif [ -z "$L2_CKPT" ]; then say "L2_CKPT 가 없어 stackL 을 건너뜀"; fail=1
  elif ! chk "$L2_CKPT" "$L2_MD5" L2_CKPT; then fail=1
  else
    mapfile -t E < <(extras --extra "standalone:")
    say "stackL 시작"
    run "$OUT/stack_lidar.log" "$PY" tools/stack_complement.py --base-cfg "$L2_CFG" --base-ckpt "$L2_CKPT" --base-sparse-off "${E[@]}" \
        --root "$MUSES" --out "$OUT/stack_lidar.json" --dump "$OUT/stackL_dump.npz" ${STACK_ARGS:-} || fail=1
    say "stackL 끝"
  fi
fi

if [ "$STAGE" = reread ]; then
  # 모아 둔 npz 로 읽기만 다시 돈다(모델·GPU 없이 CPU). 겹·대조·읽기 방식을 STACK_ARGS 로 바꿔 가며 쓴다.
  : "${REREAD_DUMP:?REREAD_DUMP=<자료 npz>}" "${REREAD_OUT:?REREAD_OUT=<결과 json>}"
  say "reread 시작 ($REREAD_DUMP → $REREAD_OUT)"
  run "${REREAD_OUT%.json}.log" "$PY" tools/stack_complement.py --from-dump "$REREAD_DUMP" \
      --out "$REREAD_OUT" ${STACK_ARGS:-} || fail=1
  say "reread 끝"
fi
say "RUN_DONE fail=$fail"
exit $fail
