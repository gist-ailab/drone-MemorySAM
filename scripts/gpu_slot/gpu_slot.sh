#!/usr/bin/env bash
set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SLOT_ROOT=${SLOT_ROOT:-"$HOME/gpu_slots"}

usage() {
    echo "usage: $0 {start|submit|status|stop|cancel} ..." >&2
    exit 2
}

valid_name() { [[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; }
slot_dir() { printf '%s/slot_%s' "$SLOT_ROOT" "$1"; }
log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$DIR/slot.log"; }
read_pid() {
    local value
    [[ -f $1 ]] || return 1
    read -r value < "$1" || return 1
    [[ $value =~ ^[0-9]+$ ]] || return 1
    printf '%s' "$value"
}
alive() { kill -0 "$1" 2>/dev/null; }
daemon_alive() {
    local cmd
    alive "$1" || return 1
    cmd=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null) || return 1
    [[ $cmd == *"gpu_slot.sh _daemon $2"* ]]
}
child_of_daemon() {
    local parent
    alive "$1" || return 1
    parent=$(ps -o ppid= -p "$1" 2>/dev/null)
    [[ ${parent//[[:space:]]/} == "$$" ]]
}

stop_child() {
    local pid=$1 seconds=0 pgid
    if child_of_daemon "$pid"; then
        if [[ ${2:-} == group ]]; then
            pgid=$(ps -o pgid= -p "$pid" 2>/dev/null)
            if [[ ${pgid//[[:space:]]/} == "$pid" ]]; then
                kill -TERM -- "-$pid" 2>/dev/null || :
            else
                kill -TERM "$pid" 2>/dev/null || :
            fi
        else
            kill -TERM "$pid" 2>/dev/null || :
        fi
        while child_of_daemon "$pid" && (( seconds < 60 )); do
            sleep 1
            ((seconds+=1))
        done
        if child_of_daemon "$pid"; then
            kill -KILL "$pid" 2>/dev/null || :
        fi
        wait "$pid" 2>/dev/null || :
    fi
}

cleanup() {
    local pid name
    trap - EXIT TERM INT HUP
    if pid=$(read_pid "$DIR/job.pid"); then stop_child "$pid" group; fi
    if pid=$(read_pid "$DIR/holder.pid"); then stop_child "$pid"; fi
    if [[ -f $DIR/.active_job.sh && -f $DIR/.active_name ]]; then
        read -r name < "$DIR/.active_name"
        if [[ -f $DIR/running ]]; then
            mv -- "$DIR/.active_job.sh" "$DIR/failed/$name" || :
            log "job interrupted name=$name"
        else
            mv -- "$DIR/.active_job.sh" "$DIR/queue/$name" || :
            log "job requeued name=$name"
        fi
    fi
    rm -f -- "$DIR/.active_name" "$DIR/running"
    rm -f -- "$DIR/job.pid" "$DIR/holder.pid" "$DIR/daemon.pid"
    log "daemon stopped"
}

start_holder() {
    local pid
    if [[ -n ${HOLD_CMD:-} ]]; then
        CUDA_VISIBLE_DEVICES=$GPU bash -c "exec $HOLD_CMD" >> "$DIR/slot.log" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" "$SCRIPT_DIR/gpu_hold.py" --gb "$HOLD_GB" --label "$LABEL" >> "$DIR/slot.log" 2>&1 &
    fi
    pid=$!
    printf '%s\n' "$pid" > "$DIR/holder.pid"
    log "holder started pid=$pid"
}

release_holder() {
    local pid
    if pid=$(read_pid "$DIR/holder.pid"); then
        log "holder stopping pid=$pid"
        stop_child "$pid"
    fi
    rm -f -- "$DIR/holder.pid"
    sleep 5
}

run_job() {
    local job=$1 name pid rc started ended
    name=${job##*/}
    mv -- "$job" "$DIR/.active_job.sh" || return 1
    printf '%s\n' "$name" > "$DIR/.active_name"
    log "job starting name=$name"
    release_holder
    printf '%s\n' "$name" > "$DIR/running"
    started=$(date '+%Y-%m-%d %H:%M:%S')
    CUDA_VISIBLE_DEVICES=$GPU SLOT_GPU=$GPU SLOT_NAME=$NAME setsid bash "$DIR/.active_job.sh" >> "$DIR/$name.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$DIR/job.pid"
    wait "$pid"; rc=$?
    ended=$(date '+%Y-%m-%d %H:%M:%S')
    log "job ended name=$name pid=$pid start=$started end=$ended exit=$rc"
    if (( rc == 0 )); then
        mv -- "$DIR/.active_job.sh" "$DIR/done/$name"
    else
        mv -- "$DIR/.active_job.sh" "$DIR/failed/$name"
    fi
    rm -f -- "$DIR/running" "$DIR/job.pid" "$DIR/.active_name"
    start_holder
}

case ${1:-} in
start)
    (( $# >= 6 )) || usage
    NAME=$2; valid_name "$NAME" || usage
    shift 2
    GPU= PYTHON= HOLD_GB=20 LABEL=
    while (( $# )); do
        case $1 in
            --gpu|--python|--hold-gb|--label)
                (( $# >= 2 )) || usage
                case $1 in
                    --gpu) GPU=$2 ;; --python) PYTHON=$2 ;;
                    --hold-gb) HOLD_GB=$2 ;; --label) LABEL=$2 ;;
                esac
                shift 2 ;;
            *) usage ;;
        esac
    done
    [[ -n $GPU && -n $PYTHON ]] || usage
    command -v "$PYTHON" >/dev/null 2>&1 || { echo "python not found: $PYTHON" >&2; exit 1; }
    DIR=$(slot_dir "$NAME")
    mkdir -p -- "$DIR/queue" "$DIR/done" "$DIR/failed" || exit 1
    if pid=$(read_pid "$DIR/daemon.pid") && daemon_alive "$pid" "$NAME"; then
        echo "slot already running: $NAME (pid $pid)" >&2
        exit 1
    fi
    printf 'GPU=%q\nPYTHON=%q\nHOLD_GB=%q\nLABEL=%q\nHOLD_CMD=%q\n' \
        "$GPU" "$PYTHON" "$HOLD_GB" "$LABEL" "${GPU_SLOT_HOLD_CMD:-}" > "$DIR/env"
    setsid nohup bash "$SCRIPT_DIR/gpu_slot.sh" _daemon "$NAME" </dev/null >> "$DIR/slot.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$DIR/daemon.pid"
    echo "started slot $NAME (daemon pid $pid)"
    ;;
submit)
    (( $# >= 3 )) || usage
    NAME=$2; valid_name "$NAME" || usage
    [[ -f $3 ]] || { echo "job file not found: $3" >&2; exit 1; }
    JOB=$3; shift 3
    ID=${JOB##*/}; ID=${ID%.sh}
    if (( $# )); then
        [[ $1 == --id && $# == 2 ]] || usage
        ID=$2
    fi
    valid_name "$ID" || usage
    DIR=$(slot_dir "$NAME")
    [[ -d $DIR/queue ]] || { echo "slot not found: $NAME" >&2; exit 1; }
    stamp=$(date '+%Y%m%d%H%M%S%N')
    dest="$DIR/queue/${stamp}_${ID}.sh"
    while [[ -e $dest ]]; do
        stamp=$(date '+%Y%m%d%H%M%S%N')
        dest="$DIR/queue/${stamp}_${ID}.sh"
    done
    cp -- "$JOB" "$dest" || exit 1
    echo "$dest"
    ;;
status)
    (( $# <= 2 )) || usage
    if (( $# == 2 )); then
        valid_name "$2" || usage
        dirs=("$(slot_dir "$2")")
    else
        shopt -s nullglob
        dirs=("$SLOT_ROOT"/slot_*)
    fi
    for DIR in "${dirs[@]}"; do
        [[ -d $DIR ]] || continue
        NAME=${DIR##*/slot_}
        GPU='?'; [[ -f $DIR/env ]] && . "$DIR/env"
        daemon=no; holder=no; running='-'
        if pid=$(read_pid "$DIR/daemon.pid") && daemon_alive "$pid" "$NAME"; then daemon="yes ($pid)"; fi
        if pid=$(read_pid "$DIR/holder.pid") && alive "$pid"; then holder="yes ($pid)"; fi
        [[ -f $DIR/running ]] && read -r running < "$DIR/running"
        echo "slot=$NAME gpu=$GPU daemon=$daemon holder=$holder running=$running"
        shopt -s nullglob
        files=("$DIR"/queue/*.sh)
        echo "queued: ${files[*]##*/}"
        echo "last log lines:"
        [[ -f $DIR/slot.log ]] && tail -n 5 "$DIR/slot.log"
    done
    ;;
stop)
    [[ $# == 2 || ( $# == 3 && $3 == --force ) ]] || usage
    NAME=$2; valid_name "$NAME" || usage
    DIR=$(slot_dir "$NAME")
    [[ -d $DIR ]] || { echo "slot not found: $NAME" >&2; exit 1; }
    if [[ -f $DIR/running && ${3:-} != --force ]]; then
        pid=$(read_pid "$DIR/job.pid") || pid='?'
        echo "job running (pid $pid); use --force to stop" >&2
        exit 1
    fi
    if pid=$(read_pid "$DIR/daemon.pid") && daemon_alive "$pid" "$NAME"; then
        kill -TERM "$pid" || exit 1
        for ((i=0; i<65; i++)); do
            daemon_alive "$pid" "$NAME" || break
            sleep 1
        done
        if daemon_alive "$pid" "$NAME"; then echo "daemon did not stop: $pid" >&2; exit 1; fi
    fi
    echo "stopped slot $NAME"
    ;;
cancel)
    (( $# == 3 )) || usage
    NAME=$2; valid_name "$NAME" || usage
    [[ $3 == *.sh ]] && valid_name "$3" || usage
    DIR=$(slot_dir "$NAME")
    [[ -f $DIR/queue/$3 ]] || { echo "queued job not found: $3" >&2; exit 1; }
    mv -- "$DIR/queue/$3" "$DIR/failed/$3.cancelled" || exit 1
    echo "cancelled $3"
    ;;
_daemon)
    (( $# == 2 )) || usage
    NAME=$2; valid_name "$NAME" || usage
    DIR=$(slot_dir "$NAME")
    [[ -f $DIR/env ]] || exit 1
    . "$DIR/env"
    trap cleanup EXIT
    trap 'exit 0' TERM INT HUP
    log "daemon started pid=$$ gpu=$GPU"
    start_holder
    retry_at=0
    while :; do
        shopt -s nullglob
        jobs=("$DIR"/queue/*.sh)
        if (( ${#jobs[@]} )); then
            run_job "${jobs[0]}"
            retry_at=0
            continue
        fi
        if pid=$(read_pid "$DIR/holder.pid") && ! child_of_daemon "$pid"; then
            wait "$pid" 2>/dev/null || :
            rm -f -- "$DIR/holder.pid"
            retry_at=$((SECONDS + 30))
            log "holder exited unexpectedly; retry in 30s"
        fi
        if [[ ! -f $DIR/holder.pid ]] && (( SECONDS >= retry_at )); then
            start_holder
        fi
        sleep 1
    done
    ;;
*) usage ;;
esac
