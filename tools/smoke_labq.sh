#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
cleanup() {
  if [[ -f "$tmp/state/slots.yaml" ]]; then
    LABQ_KEEP_IDLE=0 python3 "$repo_root/scripts/labq/labq.py" release localhost-fake 0 >/dev/null 2>&1 || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
mkdir -p "$tmp/repo/configs" "$tmp/repo/scripts/labq" "$tmp/repo/scripts/gpu_slot" "$tmp/ws" "$tmp/state"
cp "$repo_root/scripts/labq/job_wrapper.sh" "$tmp/repo/scripts/labq/"
cp "$repo_root/scripts/gpu_slot/gpu_hold.py" "$tmp/repo/scripts/gpu_slot/"
cat > "$tmp/repo/configs/levine-demo.yaml" <<'CFG'
# preserve me
SAVE_DIR: './outputs/ReliaDINO/levine_experiment' # save comment
MODEL:
  NAME: ReliaDINO
DATASET:
  NAME: MUSES
  ROOT: '/old/MUSES' # root comment
TEST:
  FILE: "/old/MUSES" # test comment
OTHER: unchanged # untouched
CFG
cat > "$tmp/servers.yaml" <<YAML
localhost-fake:
  ws: $tmp/ws
  python: /usr/bin/python3
  pylibs: ''
  gpu_mem_gb: 24
  gpus: [0]
  shared: false
  launcher: setsid
  dset: {MUSES: $tmp/dset/MUSES}
  env: {}
YAML
mkdir -p "$tmp/dset/MUSES"
cat > "$tmp/fake_ssh" <<'SH'
#!/usr/bin/env bash
[[ "$1" == localhost-fake ]] || exit 1
shift
bash -c "$1"
SH
chmod +x "$tmp/fake_ssh"
cat > "$tmp/notify" <<'SH'
#!/usr/bin/env bash
printf '%s\t%s\n' "$1" "$2" >> "$LABQ_NOTIFY_LOG"
SH
chmod +x "$tmp/notify"
printf '0, GPU-fake-0, 0, 0\n1, GPU-outside-list, 0, 0\n' > "$tmp/smi"
export LABQ_REPO="$tmp/repo" LABQ_STATE="$tmp/state" LABQ_SERVERS="$tmp/servers.yaml"
export LABQ_LEASE_DIR="$tmp/leases" LABQ_LEASE_LOCK="$tmp/lease.lock"
export LABQ_SSH="$tmp/fake_ssh" LABQ_NVSMI="$tmp/smi" LABQ_NO_GIT=1
printf '#!/bin/sh\necho '"'"'{"enabled": true, "wanted": true, "hosts": []}'"'"'\n' > "$tmp/secure"; chmod +x "$tmp/secure"; export LABQ_SECURE_CMD="$tmp/secure"   # GPU 확보 버튼(lab-queue SPEC §20) 가짜: 켜짐·대기 있음
export LABQ_FAKE_LAUNCH=1 LABQ_TEST_OBSERVE_INTERVAL=0 LABQ_NOTIFY_CMD="$tmp/notify"
export LABQ_NOTIFY_LOG="$tmp/notifications" LABQ_KEEP_IDLE=0
labq() { python3 "$repo_root/scripts/labq/labq.py" "$@"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
mkdir -p "$LABQ_LEASE_DIR"
python3 - <<'PY'
import datetime as dt, json, os, pathlib
p = pathlib.Path(os.environ['LABQ_LEASE_DIR']) / 'other.json'
p.write_text(json.dumps({'owner': 'lab-queue', 'host': 'localhost-fake', 'gpu': '0',
                         'expires_at': (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=30)).isoformat()}))
PY
labq add --cfg configs/levine-demo.yaml --id job-one --dataset MUSES >/dev/null
labq add --cfg configs/levine-demo.yaml --id job-two >/dev/null
if labq add --cfg configs/levine-demo.yaml --id job-one >/dev/null 2>&1; then fail 'duplicate add accepted'; fi
labq cancel job-two
[[ -f "$tmp/state/failed/job-two.yaml" ]] || fail 'cancel failed'
labq tick
compgen -G "$tmp/state/queue/*job-one.yaml" >/dev/null || fail 'foreign lease did not block free GPU'
[[ ! -f "$LABQ_LEASE_DIR/labq--localhost-fake--0.json" ]] || fail 'labq claimed foreign lease'
grep -q 'lease 양보' "$tmp/state/labq.log" || fail 'foreign lease yield not logged'
labq status-json | python3 -c 'import json,sys; assert any(x["owner"] == "lab-queue" for x in json.load(sys.stdin)["leases"])' || fail 'status-json omitted foreign lease'
python3 - <<'PY'
import datetime as dt, json, os, pathlib
p = pathlib.Path(os.environ['LABQ_LEASE_DIR']) / 'other.json'
data = json.loads(p.read_text())
data['expires_at'] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=1)).isoformat()
p.write_text(json.dumps(data))
PY
labq tick
[[ -f "$tmp/state/running/job-one.yaml" ]] || fail 'job not running'
lease="$LABQ_LEASE_DIR/labq--localhost-fake--0.json"
python3 - "$lease" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
assert d['owner'] == 'labq' and d['kind'] == 'job' and d['job'] == 'job-one'
assert d['gpu'] == '0' and d['project'] == 'drone-MemorySAM'
d['expires_at'] = '2000-01-01T00:00:00+00:00'
open(p, 'w').write(json.dumps(d))
PY
labq tick
python3 - "$lease" <<'PY'
import datetime as dt, json, sys
d = json.load(open(sys.argv[1]))
assert dt.datetime.fromisoformat(d['expires_at']) > dt.datetime.now(dt.timezone.utc)
PY
if compgen -G "$tmp/state/queue/*job-one.yaml" >/dev/null; then fail 'job still queued'; fi
actual=$(find "$tmp/ws/jobs/job-one/repo/configs" -name 'localhost-fake-demo.yaml' -print -quit)
[[ -n "$actual" ]] || fail 'derived config missing'
cat > "$tmp/expected" <<CFG
# preserve me
SAVE_DIR: './outputs/ReliaDINO/localhost-fake_experiment' # save comment
MODEL:
  NAME: ReliaDINO
DATASET:
  NAME: MUSES
  ROOT: '$tmp/dset/MUSES' # root comment
TEST:
  FILE: "$tmp/dset/MUSES" # test comment
OTHER: unchanged # untouched
CFG
diff -u "$tmp/expected" "$actual" || fail 'derived config changed unrelated text'
# A busy allowlisted GPU and an otherwise free unlisted GPU must both be rejected.
printf '0, GPU-fake-0, 5001, 0\n1, GPU-outside-list, 0, 0\n' > "$tmp/smi"
if labq hold localhost-fake 0 >/dev/null 2>&1; then fail 'busy GPU accepted'; fi
if labq hold localhost-fake 1 >/dev/null 2>&1; then fail 'unlisted GPU accepted'; fi
printf '0, GPU-fake-0, 0, 0\n1, GPU-outside-list, 0, 0\n' > "$tmp/smi"
# Finish the fake job; labq must not hold by itself, only the GPUs lab-queue lists (SPEC-queue §20).
printf 'DONE 0\n' > "$tmp/ws/jobs/job-one/state"
labq tick
[[ ! -f "$lease" ]] || fail 'post-job hold created without lab-queue slot'
printf '#!/bin/sh\necho '"'"'{"enabled": true, "fresh": true, "slots": [{"host": "localhost-fake", "gpu": 0, "uuid": "GPU-fake-0"}], "keep": []}'"'"'\n' > "$tmp/secure"
labq tick
[[ -f "$lease" ]] || fail 'lab-queue slot not held'
labq release localhost-fake 0
[[ ! -f "$lease" ]] || fail 'holder lease not deleted'
# A completed job without a replacement holder must release its lease.
export LABQ_KEEP_IDLE=0
labq add --cfg configs/levine-demo.yaml --id job-three >/dev/null
export LABQ_DISPATCH=0
printf '#!/bin/sh\necho '"'"'{"enabled": true, "fresh": true, "slots": [], "keep": []}'"'"'\n' > "$tmp/secure"   # lab-queue 가 점유 목록을 비움
labq tick
compgen -G "$tmp/state/queue/*job-three.yaml" >/dev/null || fail 'LABQ_DISPATCH=0 placed a job'
[[ ! -f "$lease" ]] || fail 'LABQ_DISPATCH=0 started a holder'
unset LABQ_DISPATCH
labq tick
[[ -f "$tmp/state/running/job-three.yaml" && -f "$lease" ]] || fail 'second job not launched'
printf 'DONE 0\n' > "$tmp/ws/jobs/job-three/state"
labq tick
[[ ! -f "$lease" ]] || fail 'finished job lease not deleted'
# A handoff request stops the verified holder and invokes lab-queue.
cat > "$tmp/fake_labqueue" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$LABQ_HANDOFF_LOG"
SH
chmod +x "$tmp/fake_labqueue"
export LABQ_LABQUEUE_CMD="$tmp/fake_labqueue" LABQ_HANDOFF_LOG="$tmp/handoffs"
labq hold localhost-fake 0
python3 - "$lease" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
assert d['kind'] == 'hold' and d['handoff'] is True
d['requested_by'] = 'test-user'
d['requested_at'] = '2026-12-23T00:00:00+00:00'
open(p, 'w').write(json.dumps(d))
PY
labq tick
grep -q 'lease handoff localhost-fake 0 --owner labq' "$tmp/handoffs" || fail 'handoff command not called'
[[ $(labq status-json | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["slots"]))') == 0 ]] || fail 'holder not stopped for handoff'
[[ ! -f "$lease" ]] || fail 'handoff left owned lease behind'
grep -q 'GPU 인계: localhost-fake GPU 0 → test-user' "$tmp/notifications" || fail 'handoff notification missing'
printf 'PASS labq offline smoke\n'
