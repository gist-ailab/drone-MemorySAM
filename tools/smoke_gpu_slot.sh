#!/usr/bin/env bash
set -u

REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SLOT_SCRIPT="$REPO/scripts/gpu_slot/gpu_slot.sh"
SLOT_ROOT=$(mktemp -d)
export SLOT_ROOT
NAME=smoke
DIR="$SLOT_ROOT/slot_$NAME"
passed=0

fail() { echo "FAIL: $*"; exit 1; }
pass() { echo "PASS: $*"; passed=$((passed + 1)); }
cleanup() {
    bash "$SLOT_SCRIPT" stop "$NAME" --force >/dev/null 2>&1 || :
    rm -rf -- "$SLOT_ROOT"
}
trap cleanup EXIT

cat > "$SLOT_ROOT/fake-holder.sh" <<'EOF'
#!/usr/bin/env bash
trap 'exit 0' TERM INT
while :; do sleep 0.2 & wait $!; done
EOF
chmod +x "$SLOT_ROOT/fake-holder.sh"
export GPU_SLOT_HOLD_CMD="bash $SLOT_ROOT/fake-holder.sh"

bash "$SLOT_SCRIPT" start "$NAME" --gpu GPU-fake --python "$(command -v python3)" --label smoke >/dev/null || fail start
for ((i=0; i<50; i++)); do
    [[ -f $DIR/holder.pid ]] && kill -0 "$(cat "$DIR/holder.pid")" 2>/dev/null && break
    sleep 0.1
done
[[ -f $DIR/holder.pid ]] && kill -0 "$(cat "$DIR/holder.pid")" 2>/dev/null || fail holder
pass "holder alive"

cat > "$SLOT_ROOT/first.sh" <<EOF
sleep 3
echo first >> "$SLOT_ROOT/order"
echo ok
EOF
cat > "$SLOT_ROOT/second.sh" <<EOF
sleep 3
echo second >> "$SLOT_ROOT/order"
echo ok
EOF
first=$(bash "$SLOT_SCRIPT" submit "$NAME" "$SLOT_ROOT/first.sh" --id first) || fail submit-first
second=$(bash "$SLOT_SCRIPT" submit "$NAME" "$SLOT_ROOT/second.sh" --id second) || fail submit-second
first=${first##*/}; second=${second##*/}
for ((i=0; i<350; i++)); do
    [[ -f $DIR/done/$first && -f $DIR/done/$second && -f $DIR/holder.pid ]] && break
    sleep 0.1
done
[[ -f $DIR/done/$first && -f $DIR/done/$second ]] || fail "jobs not in done"
[[ $(cat "$SLOT_ROOT/order") == $'first\nsecond' ]] || fail "FIFO order"
pass "two jobs completed in FIFO order"
holder=$(cat "$DIR/holder.pid")
kill -0 "$holder" 2>/dev/null || fail "holder not restored"
awk '
    /holder started/ && state == 0 { state = 1; next }
    /job starting/ && state == 1 { state = 2; next }
    /job ended/ && state == 2 { state = 3; next }
    /holder started/ && state == 3 { found = 1 }
    END { exit !found }
' "$DIR/slot.log" || fail "hold-job-hold sequence"
pass "holder restored after jobs"

cat > "$SLOT_ROOT/fail.sh" <<'EOF'
exit 3
EOF
failed=$(bash "$SLOT_SCRIPT" submit "$NAME" "$SLOT_ROOT/fail.sh" --id fail) || fail submit-fail
failed=${failed##*/}
for ((i=0; i<150; i++)); do
    [[ -f $DIR/failed/$failed ]] && break
    sleep 0.1
done
[[ -f $DIR/failed/$failed ]] || fail "failed job missing"
grep -q "name=$failed .*exit=3" "$DIR/slot.log" || fail "exit code missing"
pass "failed job recorded"

daemon=$(cat "$DIR/daemon.pid")
holder=$(cat "$DIR/holder.pid")
bash "$SLOT_SCRIPT" stop "$NAME" >/dev/null || fail stop
kill -0 "$daemon" 2>/dev/null && fail "daemon left running"
kill -0 "$holder" 2>/dev/null && fail "holder left running"
pass "stop leaves no processes"
echo "PASS: gpu slot smoke test ($passed checks)"
