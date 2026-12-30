#!/usr/bin/env python3
"""Hub-side GPU queue. Requires Python 3 and PyYAML only."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import fcntl
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

import yaml

HERE = Path(__file__).resolve().parent
NO_GIT = os.getenv("LABQ_NO_GIT") == "1"
# 빈 GPU 기준(user 2026-12-23): 남의 소형 프로세스 합 4GiB 이하는 무시 → 사용 메모리 4096MiB 이하 · 사용률 10% 이하.
FOREIGN_IGNORE_MB = int(os.getenv("LABQ_FOREIGN_IGNORE_MB", "4096"))
FREE_MEM_MB = int(os.getenv("LABQ_FREE_MEM_MB", "4096"))
REPO = Path(os.getenv("LABQ_REPO", str(HERE.parents[1]))) if NO_GIT else HERE.parents[1]
STATE = Path(os.getenv("LABQ_STATE", "~/.local/state/labq")).expanduser()
SERVERS = Path(os.getenv("LABQ_SERVERS", str(HERE / "servers.yaml")))
Q = shlex.quote
LEASE_DIR = Path(os.getenv("LABQ_LEASE_DIR", "~/.local/state/lab-queue/leases")).expanduser()
LEASE_LOCK = Path(os.getenv("LABQ_LEASE_LOCK", "~/.local/state/lab-queue/lock")).expanduser()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@contextlib.contextmanager
def lease_lock():
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    LEASE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LEASE_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def lease_path(host, gpu):
    return LEASE_DIR / f"labq--{host}--{gpu}.json"


def lease_records():
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(LEASE_DIR.glob("*.json")):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, ValueError) as e:
            log(f"invalid lease {path}: {e}")
    return records


def live_foreign_lease(host, gpu, records=None):
    instant = dt.datetime.now(dt.timezone.utc)
    for record in records if records is not None else lease_records():
        if record.get("host") != host or str(record.get("gpu")) != str(gpu) or record.get("owner") == "labq":
            continue
        try:
            expires = dt.datetime.fromisoformat(record["expires_at"])
            if expires.tzinfo and expires > instant:
                return True
        except (KeyError, TypeError, ValueError):
            continue
    return False


def write_lease(host, gpu, job="", name="", kind="hold"):
    with lease_lock():
        if live_foreign_lease(host, gpu):
            log(f"lease 양보 {host} GPU {gpu}")
            return False
        path = lease_path(host, gpu)
        try:
            old = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            old = {}
        record = {"owner": "labq", "host": host, "gpu": str(gpu), "job": job,
                  "name": name[:28], "project": "drone-MemorySAM", "kind": kind,
                  "started_at": old.get("started_at", now()),
                  "expires_at": (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=30)).isoformat(timespec="seconds")}
        if kind == "hold":
            record["handoff"] = True
            for key in ("requested_by", "requested_at"):
                if key in old:
                    record[key] = old[key]
        fd, temp = tempfile.mkstemp(dir=LEASE_DIR, prefix=".labq-")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(record, stream, ensure_ascii=False)
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return True


def delete_lease(host, gpu):
    with lease_lock():
        lease_path(host, gpu).unlink(missing_ok=True)


def log(message):
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "labq.log").open("a") as f:
        f.write(f"{now()} {message}\n")


def run(argv, timeout=300, check=True, **kw):
    p = subprocess.run(argv, text=True, capture_output=True, timeout=timeout, **kw)
    if check and p.returncode:
        raise RuntimeError(f"{' '.join(map(str, argv[:3]))}: {p.stderr.strip() or p.stdout.strip()}")
    return p


def ssh(alias, command, timeout=300, check=True):
    override = os.getenv("LABQ_SSH")
    # A bash command wrapper also accepts exported shell functions in offline tests.
    argv = ["bash", "-c", '"$@"', "labq-ssh", *shlex.split(override), alias, command] if override else [
        "ssh", "-n", "-o", "ConnectTimeout=10", alias, command]
    return run(argv, timeout=timeout, check=check)


def registry():
    data = yaml.safe_load(SERVERS.read_text())
    if not isinstance(data, dict):
        raise ValueError("servers.yaml must be a mapping")
    for alias, spec in data.items():
        if not isinstance(spec.get("gpus"), list):
            raise ValueError(f"{alias}: gpus must be a list")
        # 빈 목록 = 그 서버를 잠시 배치 대상에서 뺀다(동기화·점검은 계속).
        if spec.get("launcher") not in ("tmux", "setsid"):
            raise ValueError(f"{alias}: invalid launcher")
    return data


def init():
    for name in ("queue", "running", "done", "failed"):
        (STATE / name).mkdir(parents=True, exist_ok=True)


def read_yaml(path, default=None):
    if not path.exists():
        return default
    return yaml.safe_load(path.read_text())


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".labq-")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    os.replace(temp, path)


def jobs(folder):
    return [(p, read_yaml(p)) for p in sorted((STATE / folder).glob("*.yaml"))]


def slots():
    return read_yaml(STATE / "slots.yaml", []) or []


def save_slots(items):
    write_yaml(STATE / "slots.yaml", items)


def notify(title, body, key=None, minutes=None):
    if key:
        records = read_yaml(STATE / "notifications.yaml", {}) or {}
        last = records.get(key, 0)
        if last and (minutes is None or time.time() - last < minutes * 60):
            return
        records[key] = time.time()
        write_yaml(STATE / "notifications.yaml", records)
    override = os.getenv("LABQ_NOTIFY_CMD")
    if override:
        run(shlex.split(override) + [title, body], check=False)
        return
    try:
        user = os.getenv("USER", "")
        p = run(["pgrep", "-u", user, "gnome-shell"], check=False)
        if p.returncode == 0:
            pid = p.stdout.splitlines()[0]
            raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            env = os.environ.copy()
            for item in raw:
                k, _, v = item.partition(b"=")
                if k.decode(errors="ignore") in ("DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
                    env[k.decode()] = v.decode(errors="ignore")
            subprocess.run(["notify-send", title, body], env=env, capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    try:
        cred = Path("~/.config/lab-status/ntfy.env").expanduser()
        if cred.exists():
            if cred.stat().st_mode & 0o777 != 0o600:
                log("ntfy skipped: ntfy.env mode is not 600")
            else:
                vals = {}
                for line in cred.read_text().splitlines():
                    if "=" in line and not line.lstrip().startswith("#"):
                        k, v = line.split("=", 1)
                        vals[k.strip()] = v.strip().strip("\"'")
                if vals.get("NTFY_URL"):
                    ascii_title = title if title.isascii() else "labq"
                    payload = body if title.isascii() else f"{title}\n{body}"
                    headers = {"Title": ascii_title}
                    if vals.get("NTFY_TOKEN"):
                        headers["Authorization"] = "Bearer " + vals["NTFY_TOKEN"]
                    req = urllib.request.Request(vals["NTFY_URL"], payload.encode(), headers, method="POST")
                    urllib.request.urlopen(req, timeout=8).close()
    except Exception as e:
        log(f"ntfy delivery failed: {type(e).__name__}")
    try:
        hub = os.getenv("LABQ_INBOX_REPO", "/mnt/HDD1/Workspace/src/Project/Drone24/detection/drone-MemorySAM")
        run(["lab-inbox", "send", hub, "--to", "manager", "--type", "note", "--body", f"{title}: {body}"], timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def git(*args, check=True):
    return run(["git", "-C", str(REPO), *args], check=check)


def source_cfg(path):
    if Path(path).is_absolute() or ".." in Path(path).parts or not path.startswith("configs/"):
        raise ValueError("--cfg must be a repo-relative configs path")
    if NO_GIT:
        return (REPO / path).read_text()
    return git("show", f"origin/develop:{path}").stdout


def fetch():
    if not NO_GIT:
        git("fetch", "origin", "develop")


def make_archive(ref=None):
    if NO_GIT:
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode="w:gz") as tar:
            for p in REPO.rglob("*"):
                if any(s in p.parts for s in (".git", ".claude", "__pycache__")) or not p.is_file():
                    continue
                tar.add(p, p.relative_to(REPO))
        sha = "smoke" + __import__("hashlib").sha256(blob.getvalue()).hexdigest()[:7]
        return sha, blob.getvalue()
    ref = ref or "origin/develop"
    sha = git("rev-parse", ref).stdout.strip()[:12]
    b = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar.gz", ref], capture_output=True, check=True).stdout
    return sha, b


def sync_one(alias, spec, sha, blob):
    deadline = time.monotonic() + 300
    def remote(command, check=True):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(["ssh", alias], 300)
        return ssh(alias, command, timeout=remaining, check=check)
    ws = spec["ws"]
    target = f"{ws}/code/{sha}"
    if remote(f"test -f {Q(target + '/.ok')}", check=False).returncode == 0:
        remote(f"ln -sfn {Q(sha)} {Q(ws + '/code/current')}")
        return "cached"
    if remote(f"test -e {Q(target)}", check=False).returncode == 0:
        raise RuntimeError(f"existing incomplete code directory is untouched: {target}")
    staging = f"{ws}/code/.{sha}.{os.getpid()}.{time.time_ns()}.staging"
    remote(f"mkdir -p {Q(ws + '/code')} {Q(staging)}")
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as f:
        f.write(blob)
        local_tar = f.name
    remote_tar = f"{ws}/code/{sha}.tar.gz"
    try:
        if NO_GIT:
            shutil.copy2(local_tar, remote_tar)
        else:
            run(["rsync", "-e", "ssh -o ConnectTimeout=10", local_tar, f"{alias}:{remote_tar}"], timeout=max(1, deadline - time.monotonic()))
        remote(f"tar -xzf {Q(remote_tar)} -C {Q(staging)} && rm -f {Q(remote_tar)} && touch {Q(staging + '/.ok')} && mv -T {Q(staging)} {Q(target)} && ln -sfn {Q(sha)} {Q(ws + '/code/current')}")
    finally:
        os.unlink(local_tar)
    return "synced"


def sync_selected(names=None):
    fetch()
    sha, blob = make_archive()
    for alias, spec in registry().items():
        if names and alias not in names:
            continue
        try:
            print(f"{alias}: {sync_one(alias, spec, sha, blob)} {sha}")
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
            print(f"WARNING {alias}: {e}", file=sys.stderr)
    return sha


def gpu_rows(alias):
    fake = os.getenv("LABQ_NVSMI")
    output = Path(fake).read_text() if fake else ssh(alias, "nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits", timeout=30).stdout
    # [user 규칙 2026-12-23 "다른사람이 점유중인 지피유에는 덮어씌우지않는걸 규칙으로"] 우리 holder 가 아닌
    # compute 프로세스가 하나라도 있으면(크기·소유자 무관) 그 GPU 는 점유로 본다. util 이 [N/A] 등 숫자가 아니면 행을 버려 빈 GPU 후보에서 뺀다.
    fake_apps = os.getenv("LABQ_NVSMI_APPS")
    if fake:
        apps = Path(fake_apps).read_text() if fake_apps else ""
    else:
        apps = ssh(alias, "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits", timeout=30, check=False).stdout
    ours = {str(s["pid"]) for s in slots() if s["server"] == alias}
    # [user 2026-12-23 "작은건 그냥 두자 규정은 4기가 이내는 무시"] 남의 프로세스 메모리 합이 GPU 당 4GiB 이하면 무시한다.
    foreign_mb = {}
    for line in apps.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[1] not in ours:
            try:
                mb = int(parts[2]) if len(parts) >= 3 else FOREIGN_IGNORE_MB + 1
            except ValueError:
                mb = FOREIGN_IGNORE_MB + 1   # 크기를 모르면 점유로 본다
            foreign_mb[parts[0]] = foreign_mb.get(parts[0], 0) + mb
    busy = {u for u, mb in foreign_mb.items() if mb > FOREIGN_IGNORE_MB}
    rows = []
    for line in output.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 4:
            try:
                rows.append({"index": parts[0], "uuid": parts[1], "used": int(parts[2]), "util": int(parts[3]),
                             "foreign": parts[1] in busy})
            except ValueError:
                pass
    return rows


def allowed_rows(alias, spec):
    allowed = {str(g) for g in spec["gpus"]}
    return [(g, r) for r in gpu_rows(alias) for g in spec["gpus"] if str(g) in (r["index"], r["uuid"]) and str(g) in allowed]


def free_gpus(alias, spec):
    return scan_free_gpus({alias: spec})[alias]


def scan_free_gpus(candidates):
    if not candidates:
        return {}
    def observe(aliases):
        with ThreadPoolExecutor(max_workers=len(aliases)) as pool:
            futures = {alias: pool.submit(allowed_rows, alias, candidates[alias]) for alias in aliases}
            result = {}
            for alias, future in futures.items():
                try:
                    result[alias] = {str(g) for g, row in future.result() if row["used"] <= FREE_MEM_MB and row["util"] <= 10 and not row.get("foreign")}
                except Exception as e:
                    log(f"GPU scan failed {alias}: {e}")
                    result[alias] = set()
            return result
    first = observe(list(candidates))
    if not any(first.values()):
        return {alias: [] for alias in candidates}
    interval = float(os.getenv("LABQ_TEST_OBSERVE_INTERVAL", "0")) if NO_GIT else 180.0
    time.sleep(interval)
    second = observe([alias for alias in candidates if first[alias]])
    records = lease_records()
    free = {}
    for alias, spec in candidates.items():
        free[alias] = []
        for gpu in spec["gpus"]:
            if str(gpu) not in first[alias] & second.get(alias, set()):
                continue
            if live_foreign_lease(alias, gpu, records):
                log(f"lease 양보 {alias} GPU {gpu}")
            else:
                free[alias].append(str(gpu))
    return free


def holder_alive(item):
    p = ssh(item["server"], f"ps -p {int(item['pid'])} -o args=", check=False)
    status = ssh(item["server"], f"ps -p {int(item['pid'])} -o stat=", check=False)
    return p.returncode == 0 and status.returncode == 0 and not status.stdout.strip().startswith("Z") and "gpu_hold.py" in p.stdout


def clean_slots():
    live = []
    for item in slots():
        try:
            if holder_alive(item):
                live.append(item)
            else:
                delete_lease(item["server"], item["gpu"])
                notify("GPU holder 종료", f"{item['server']} GPU {item['gpu']} pid {item['pid']}", f"holder-died:{item['server']}:{item['gpu']}:{item['pid']}")
                log(f"holder died {item['server']} {item['gpu']} pid={item['pid']}")
        except Exception:
            live.append(item)  # Network failure is not evidence of death.
    save_slots(live)
    return live


def hold_gpu(alias, gpu, spec, gb=None, label="labq", already_free=False, lease_claimed=False):
    if handoff_cooldown(alias, gpu):
        raise RuntimeError("handoff cooldown active")
    if str(gpu) not in {str(x) for x in spec["gpus"]}:
        raise ValueError("GPU outside allowlist")
    if any(x["server"] == alias and str(x["gpu"]) == str(gpu) for x in slots()):
        raise ValueError("holder already recorded")
    if NO_GIT is False or os.getenv("LABQ_NVSMI"):
        row = next((r for g, r in allowed_rows(alias, spec) if str(g) == str(gpu)), None)
        if row is None or row.get("foreign"):
            raise RuntimeError(f"pre-hold recheck: {alias} GPU {gpu} 는 다른 사용자가 점유 중이거나 조회 불가")
    if not already_free and str(gpu) not in {str(x) for x in free_gpus(alias, spec)}:
        raise RuntimeError("GPU is not free twice 180 seconds apart")
    if not write_lease(alias, gpu, name=label, kind="hold"):
        raise RuntimeError("lease 양보")
    amount = float(gb if gb is not None else spec["gpu_mem_gb"] - 4)
    code = f"{spec['ws']}/code/current"
    if NO_GIT and os.getenv("LABQ_FAKE_LAUNCH") == "1":
        cmd = "setsid bash -c 'exec -a gpu_hold.py sleep 600' >/dev/null 2>&1 < /dev/null & echo $!"
    else:
        cmd = (f"mkdir -p {Q(spec['ws'] + '/holders')}; "
               f"CUDA_VISIBLE_DEVICES={Q(str(gpu))} setsid {Q(spec['python'])} "
               f"{Q(code + '/scripts/gpu_slot/gpu_hold.py')} --gb {amount} --label {Q(label)} "
               f"> {Q(spec['ws'] + '/holders/' + str(gpu) + '.log')} 2>&1 < /dev/null & echo $!")
    try:
        pid = int(ssh(alias, cmd).stdout.strip().splitlines()[-1])
    except Exception:
        delete_lease(alias, gpu)
        raise
    item = {"server": alias, "gpu": gpu, "pid": pid, "started": now(), "gb": amount, "label": label}
    save_slots(slots() + [item])
    log(f"held {alias} GPU {gpu} pid={pid}")
    return item


def release_gpu(alias, gpu, keep_lease=False):
    match = next((s for s in slots() if s["server"] == alias and str(s["gpu"]) == str(gpu)), None)
    if not match:
        raise ValueError("no owned holder")
    if holder_alive(match):
        ssh(alias, f"kill -TERM {int(match['pid'])}")
        for _ in range(30):
            if not holder_alive(match):
                break
            time.sleep(1)
        else:
            raise RuntimeError("holder did not stop")
    save_slots([s for s in slots() if s != match])
    if not keep_lease:
        delete_lease(alias, gpu)
    log(f"released {alias} GPU {gpu}")
    return match


def handoff_cooldown(host, gpu):
    until = (read_yaml(STATE / "handoff-cooldown.yaml", {}) or {}).get(f"{host}:{gpu}", 0)
    return until > time.time()


def check_handoffs(reg=None):
    reg = reg or registry()
    for item in slots():
        host, gpu = item["server"], item["gpu"]
        with lease_lock():
            try:
                record = json.loads(lease_path(host, gpu).read_text())
            except (OSError, ValueError):
                continue
        if record.get("owner") != "labq" or record.get("kind") != "hold" or not all(record.get(k) for k in ("requested_by", "requested_at")):
            continue
        if any(job["dataset"] in reg[host]["dset"] and reg[host]["gpu_mem_gb"] >= job["mem"]
               for _, job in jobs("queue")):
            continue
        try:
            release_gpu(host, gpu, keep_lease=True)
            command = shlex.split(os.getenv("LABQ_LABQUEUE_CMD", "lab-queue"))
            if command and shutil.which(command[0]):
                result = run(command + ["lease", "handoff", host, str(gpu), "--owner", "labq"], check=False)
                if result.returncode:
                    log(f"handoff command failed {host} GPU {gpu}: {result.stderr.strip()}")
                    delete_lease(host, gpu)
                else:
                    with lease_lock():
                        path = lease_path(host, gpu)
                        if path.exists():
                            try:
                                if json.loads(path.read_text()).get("owner") == "labq":
                                    path.unlink()
                            except (OSError, ValueError):
                                pass
            else:
                log(f"lab-queue command unavailable; deleting lease {host} GPU {gpu}")
                delete_lease(host, gpu)
            cooldown = read_yaml(STATE / "handoff-cooldown.yaml", {}) or {}
            cooldown[f"{host}:{gpu}"] = time.time() + 30 * 60
            write_yaml(STATE / "handoff-cooldown.yaml", cooldown)
            message = f"GPU 인계: {host} GPU {gpu} → {record['requested_by']}"
            log(message)
            notify("GPU 인계", message)
        except Exception as e:
            log(f"handoff failed {host} GPU {gpu}: {e}")


def scalar_replace(line, value):
    m = re.match(r"^(\s*[A-Za-z_]+\s*:\s*)(.*?)(\r?\n?)$", line)
    if not m:
        return line
    raw = m.group(2)
    quote = raw[:1] if raw[:1] in ("'", '"') else ""
    if quote:
        end = raw.find(quote, 1)
        suffix = raw[end + 1:] if end >= 0 else ""
    else:
        comment = raw.find("#")
        suffix = raw[comment:] if comment >= 0 else ""
        suffix = raw[:comment][len(raw[:comment].rstrip()):] + suffix if comment >= 0 else raw[len(raw.rstrip()):]
    return m.group(1) + quote + str(value) + quote + suffix + m.group(3)


# config 파일 이름·SAVE_DIR 접두어는 저장소 관례를 따른다(ssh 별칭과 다른 서버).
CFG_PREFIX = {"drone-demo": "dronedemo", "amphibious-demo": "amphibious"}


def cfg_prefix(server):
    return CFG_PREFIX.get(server, server)


def derive(text, server, root):
    cfg = yaml.safe_load(text)
    save = cfg.get("SAVE_DIR")
    if not isinstance(save, str) or not save.startswith("./outputs/ReliaDINO/"):
        raise ValueError("SAVE_DIR must begin ./outputs/ReliaDINO/")
    base = Path(save).name
    if "_" not in base:
        raise ValueError("SAVE_DIR basename must contain '_' after server prefix")
    new_save = str(Path(save).parent / (cfg_prefix(server) + "_" + base.split("_", 1)[1]))
    if save.startswith("./") and not new_save.startswith("./"):
        new_save = "./" + new_save
    section = None
    seen = set()
    result = []
    for line in text.splitlines(keepends=True):
        top = re.match(r"^([A-Za-z_][\w-]*)\s*:", line)
        if top:
            section = top.group(1)
        key = re.match(r"^\s+([A-Za-z_]+)\s*:", line)
        if top and top.group(1) == "SAVE_DIR":
            line = scalar_replace(line, new_save)
            seen.add("SAVE_DIR")
        elif key and section == "DATASET" and key.group(1) == "ROOT":
            line = scalar_replace(line, root)
            seen.add("ROOT")
        elif key and section == "TEST" and key.group(1) == "FILE":
            line = scalar_replace(line, root)
            seen.add("FILE")
        result.append(line)
    if not {"SAVE_DIR", "ROOT"} <= seen:
        raise ValueError("config missing SAVE_DIR or DATASET.ROOT")
    return "".join(result), new_save


def derived_name(cfg, server):
    base = Path(cfg).name
    return "configs/" + cfg_prefix(server) + "-" + (base.split("-", 1)[1] if "-" in base else base)


def commit_derived(path, content, job_id):
    if NO_GIT:
        return None
    wt = STATE / "repo-wt"
    if not (wt / ".git").exists():
        fetch()
        run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), "origin/develop"])
    def wt_git(*argv, check=True):
        return run(["git", "-C", str(wt), *argv], check=check)
    wt_git("fetch", "origin", "develop")
    wt_git("checkout", "--detach", "origin/develop")
    old = wt_git("show", f"HEAD:{path}", check=False)
    if old.returncode == 0 and old.stdout == content:
        return wt_git("rev-parse", "HEAD").stdout.strip()
    target = wt / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    wt_git("add", "--", path)
    wt_git("commit", "-m", f"config({job_id}): {path.split('/')[1].split('-')[0]} 판 자동 파생 — DATASET.ROOT · TEST.FILE · SAVE_DIR 만 변경 (labq)", "--", path)
    for attempt in range(3):
        push = wt_git("push", "origin", "HEAD:develop", check=False)
        if push.returncode == 0:
            break
        if attempt == 2:
            raise RuntimeError(f"derived config push failed after 3 attempts: {push.stderr.strip()}")
        wt_git("fetch", "origin", "develop")
        wt_git("rebase", "origin/develop")
    gist = wt_git("push", "gist", "HEAD:develop", check=False)
    if gist.returncode:
        log(f"gist push failed: {gist.stderr.strip()}")
    return wt_git("rev-parse", "HEAD").stdout.strip()


def launch(path, job, alias, gpu, spec):
    # [user 규칙 2026-12-23] 실행 직전 원격 재확인: 남의 compute 프로세스가 생겼으면 투입하지 않는다.
    row = next((r for g, r in allowed_rows(alias, spec) if str(g) == str(gpu)), None)
    if row is None or row.get("foreign"):
        raise RuntimeError(f"pre-launch recheck: {alias} GPU {gpu} 는 다른 사용자가 점유 중이거나 조회 불가")
    cfg_text = source_cfg(job["cfg"])
    derived, save_dir = derive(cfg_text, alias, spec["dset"][job["dataset"]])
    dcfg = derived_name(job["cfg"], alias)
    commit_sha = commit_derived(dcfg, derived, job["id"])
    sha, blob = make_archive(commit_sha)
    sync_one(alias, spec, sha, blob)
    remote = f"{spec['ws']}/jobs/{job['id']}"
    repo = remote + "/repo"
    target_cfg = repo + "/" + dcfg
    # Write the config through a temp file, then replace the hardlink atomically.
    if NO_GIT:
        local_cfg = Path(target_cfg)
        Path(remote).mkdir(parents=True, exist_ok=True)
        shutil.copytree(Path(spec["ws"]) / "code" / sha, repo, copy_function=os.link)
        local_cfg.parent.mkdir(parents=True, exist_ok=True)
        temp = local_cfg.with_suffix(local_cfg.suffix + ".tmp")
        temp.write_text(derived)
        os.replace(temp, local_cfg)
    else:
        ssh(alias, f"mkdir -p {Q(remote)} && cp -al {Q(spec['ws'] + '/code/' + sha)} {Q(repo)} && mkdir -p {Q(str(Path(target_cfg).parent))}")
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write(derived)
            tmp = f.name
        try:
            run(["rsync", "-e", "ssh -o ConnectTimeout=10", tmp, f"{alias}:{target_cfg}.tmp"])
            ssh(alias, f"mv {Q(target_cfg + '.tmp')} {Q(target_cfg)}")
        finally:
            os.unlink(tmp)
    env = {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONPATH": ":".join(x for x in (spec.get("pylibs", ""), repo, repo + "/semseg/models/sam2", repo + "/scripts/gpu_reserve" if spec["shared"] else "") if x),
        "HF_HUB_OFFLINE": "1", "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "WANDB_DISABLED": "true",
    }
    if spec["shared"]:
        env["GPU_RESERVE_GB"] = str(spec["gpu_mem_gb"] - 4)
    env.update({str(k): str(v) for k, v in spec.get("env", {}).items()})
    envstr = " ".join(f"{k}={Q(v)}" for k, v in env.items())
    command = (f"{envstr} bash {Q(repo + '/scripts/labq/job_wrapper.sh')} {Q(repo)} {Q(dcfg)} "
               f"{Q(job.get('post') or '')} {Q(spec['python'])} {Q(remote)} {Q(save_dir)}")
    if NO_GIT and os.getenv("LABQ_FAKE_LAUNCH") == "1":
        Path(remote, "state").write_text("RUNNING\n")
        Path(remote, "train.log").write_text("Epoch [1] fake progress\n")
    elif spec["launcher"] == "tmux":
        name = "labq-" + job["id"]
        ssh(alias, "tmux has-session -t labq 2>/dev/null || tmux new-session -d -s labq")
        ssh(alias, f"tmux new-window -d -t labq: -n {Q(name)} {Q(command)}")
    else:
        ssh(alias, f"setsid nohup bash -lc {Q(command)} >/dev/null 2>&1 < /dev/null &")
    record = dict(job, server=alias, gpu=gpu, code_sha=sha, remote_job_dir=remote,
                  log_path=remote + "/train.log", start=now(), start_epoch=time.time(), verified=None,
                  derived_cfg=dcfg)
    write_yaml(STATE / "running" / (job["id"] + ".yaml"), record)
    path.unlink()
    log(f"launched {job['id']} {alias} GPU {gpu} sha={sha}")
    notify("labq 작업 시작", f"{job['id']} {alias} GPU {gpu}", f"launched:{job['id']}")


def secure_state():
    """[lab-queue SPEC-queue §20, user 2026-12-23] GPU 확보 버튼과 lab-queue 가 계산한 점유 목록.

    `lab-queue secure status` 의 JSON(enabled · fresh · slots · keep · release …)을 돌려준다. 조회 실패면 None.
    점유 판단(4시간 제한 · 6시간 재점유 금지 · 상한 · 서버·메모리 적합)은 lab-queue 가 하고 labq 는 실행만 한다.
    """
    cmd = shlex.split(os.getenv("LABQ_SECURE_CMD", "lab-queue secure status"))
    try:
        if not cmd or not shutil.which(cmd[0]):
            return None
        r = run(cmd, check=False, timeout=30)
        if r.returncode:
            return None
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None


def _row_match(row, server, gpu):
    return str(row.get("host")) == str(server) and str(gpu) in {str(row.get("gpu")), str(row.get("uuid"))}


def release_all_holders(reason):
    for item in clean_slots():
        try:
            release_gpu(item["server"], item["gpu"])
            log(f"hold 해제({reason}) {item['server']} GPU {item['gpu']}")
        except Exception as e:
            log(f"hold 해제 실패({reason}) {item['server']} GPU {item['gpu']}: {e}")


def refresh_running(reg, dispatch=True):
    for path, job in jobs("running"):
        alias = job["server"]
        spec = reg[alias]
        try:
            state = ssh(alias, f"cat {Q(job['remote_job_dir'] + '/state')}", check=False)
            if state.returncode or not state.stdout.strip().startswith("DONE "):
                continue
            rc = int(state.stdout.split()[1])
            md5 = ssh(alias, f"cat {Q(job['remote_job_dir'] + '/top1.md5')}", check=False).stdout.strip()
            job.update(finished=now(), rc=rc, top1_md5=md5, result="done" if rc == 0 else "failed")
            write_yaml(STATE / job["result"] / (job["id"] + ".yaml"), job)
            path.unlink()
            log(f"finished {job['id']} rc={rc} md5={md5}")
            notify("labq 작업 완료" if rc == 0 else "labq 작업 실패", f"{job['id']} rc={rc} top1 md5={md5 or '-'}", f"finish:{job['id']}")
            # 작업 종료 직후 hold 없음(user 2026-12-23: 점유는 lab-queue 가 계산한 slots 로만).
            if not any(s["server"] == alias and str(s["gpu"]) == str(job["gpu"]) for s in slots()):
                delete_lease(alias, job["gpu"])
        except Exception as e:
            log(f"refresh failed {job['id']}: {e}")


def verify_running():
    for path, job in jobs("running"):
        if job.get("verified") or time.time() - job.get("start_epoch", time.time()) < 600:
            continue
        try:
            p = ssh(job["server"], f"grep -E 'backbone=|falling back|total_trainable|Traceback|Epoch \\[' {Q(job['log_path'])} | tail -30", check=False)
            lines = p.stdout.splitlines()
            progress = [x for x in lines if "Epoch [" in x]
            suspect = any("falling back" in x or "Traceback" in x for x in lines) or not progress
            job["verified"] = "suspect" if suspect else "ok"
            job["verification_lines"] = [x for x in lines if any(t in x for t in ("backbone=", "falling back", "total_trainable", "Traceback"))] + progress[-1:]
            write_yaml(path, job)
            notify("labq 기동 검증 " + job["verified"], f"{job['id']}\n" + "\n".join(job["verification_lines"]), f"verify:{job['id']}")
        except Exception as e:
            log(f"verification failed {job['id']}: {e}")


def tick(args):
    reg = registry()
    clean_slots()
    check_handoffs(reg)
    dispatch = os.getenv("LABQ_DISPATCH", "1") != "0" and not getattr(args, "no_dispatch", False)
    refresh_running(reg, dispatch)
    verify_running()
    for _, job in jobs("running"):
        write_lease(job["server"], job["gpu"], job=job["id"], name=job["id"], kind="job")
    for item in slots():
        write_lease(item["server"], item["gpu"], name=item["label"], kind="hold")
    if not dispatch:
        apply_secure(reg, {(j["server"], str(j["gpu"])) for _, j in jobs("running")})
        return
    occupied = {(j["server"], str(j["gpu"])) for _, j in jobs("running")}
    free = None
    def available():
        nonlocal free
        if free is None:
            free = scan_free_gpus(reg)
        return free
    for path, job in jobs("queue"):
        order = [x for x in job.get("prefer", []) if x in reg] + [x for x in reg if x not in job.get("prefer", [])]
        if job.get("only"):  # 짝 비교처럼 GPU 종류를 맞춰야 하는 작업: 이 서버들 밖으로는 내보내지 않는다
            order = [x for x in order if x in job["only"]]
        candidates = [(s["server"], s["gpu"], True) for s in slots()
                      if s["server"] in order and job["dataset"] in reg[s["server"]]["dset"]
                      and reg[s["server"]]["gpu_mem_gb"] >= job["mem"]
                      and (s["server"], str(s["gpu"])) not in occupied]
        candidates.sort(key=lambda x: order.index(x[0]))
        if not candidates:
            for alias in order:
                spec = reg[alias]
                if job["dataset"] not in spec["dset"] or spec["gpu_mem_gb"] < job["mem"]:
                    continue
                try:
                    candidates += [(alias, g, False) for g in available().get(alias, [])
                                   if (alias, str(g)) not in occupied
                                   and not any(h["server"] == alias and str(h["gpu"]) == str(g) for h in slots())]
                except Exception as e:
                    log(f"GPU scan failed {alias}: {e}")
                if candidates:
                    break
        if not candidates:
            continue
        alias, gpu, held = candidates[0]
        try:
            if held:
                release_gpu(alias, gpu, keep_lease=True)
                time.sleep(0 if NO_GIT else 5)
            if not write_lease(alias, gpu, job=job["id"], name=job["id"], kind="job"):
                continue
            launch(path, job, alias, gpu, reg[alias])
            occupied.add((alias, str(gpu)))
        except Exception as e:
            delete_lease(alias, gpu)
            log(f"launch failed {job['id']}: {e}")
            print(f"WARNING launch {job['id']}: {e}", file=sys.stderr)
    apply_secure(reg, occupied)


def apply_secure(reg, occupied=frozenset()):
    """lab-queue secure status 에 맞춰 우리 gpu_hold 를 잡고 놓는다(SPEC-queue §20)."""
    st = secure_state()
    if st is None:
        log("secure status 조회 실패 — 새 점유 없음, 기존 점유 유지")
        return
    if not st.get("enabled"):
        release_all_holders("GPU 확보 버튼 꺼짐")
        return
    if not st.get("fresh"):
        return
    want = list(st.get("slots") or []) + list(st.get("keep") or [])
    for item in clean_slots():
        if not any(_row_match(r, item["server"], item["gpu"]) for r in want):
            try:
                release_gpu(item["server"], item["gpu"])
                log(f"hold 해제(lab-queue 목록 밖) {item['server']} GPU {item['gpu']}")
            except Exception as e:
                log(f"hold 해제 실패 {item['server']} GPU {item['gpu']}: {e}")
    for row in st.get("slots") or []:
        host = str(row.get("host"))
        spec = reg.get(host)
        if spec is None:
            continue
        gpu = next((g for g in spec["gpus"] if str(g) in {str(row.get("gpu")), str(row.get("uuid"))}), None)
        if gpu is None or (host, str(gpu)) in occupied:
            continue
        if any(s["server"] == host and str(s["gpu"]) == str(gpu) for s in slots()) or handoff_cooldown(host, gpu):
            continue
        try:
            hold_gpu(host, gpu, spec, already_free=False, label="labq-secure")
        except Exception as e:
            log(f"secure hold 실패 {host} GPU {gpu}: {e}")


def doctor(names):
    print("SERVER\tSSH\tPYTHON/TORCH/TIMM\tDATASETS\tHF CACHE\tDISK GB\tGPUS")
    for alias, spec in registry().items():
        if names and alias not in names:
            continue
        try:
            ssh(alias, "true")
            py = ssh(alias, f"PYTHONPATH={Q(spec.get('pylibs', ''))} {Q(spec['python'])} -c {Q('import torch,timm; print(torch.__version__, timm.__version__)')}", check=False)
            ds = ",".join(f"{name}:{'ok' if ssh(alias, f'test -d {Q(root)}', check=False).returncode == 0 else 'MISSING'}" for name, root in spec["dset"].items())
            hf = ssh(alias, "test -d \"${HF_HOME:-$HOME/.cache/huggingface}/hub/models--timm--vit_large_patch16_dinov3.lvd1689m\"", check=False)
            disk = ssh(alias, f"df -BG --output=avail {Q(spec['ws'])} | tail -1", check=False).stdout.strip()
            seen = {str(g) for g, _ in allowed_rows(alias, spec)}
            wanted = {str(g) for g in spec["gpus"]}
            print(f"{alias}\tok\t{py.stdout.strip() if py.returncode == 0 else 'FAIL'}\t{ds}\t{'ok' if hf.returncode == 0 else 'MISSING'}\t{disk}\t{'ok' if seen == wanted else 'MISMATCH ' + str(sorted(seen))}")
        except Exception as e:
            print(f"{alias}\tFAIL\t{e}\t-\t-\t-\t-")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("sync", "doctor"):
        sp = sub.add_parser(name)
        sp.add_argument("--server")
    a = sub.add_parser("add")
    a.add_argument("--cfg", required=True)
    a.add_argument("--id", required=True)
    a.add_argument("--mem", type=float, default=24)
    a.add_argument("--dataset")
    a.add_argument("--prefer", default="")
    a.add_argument("--only", default="", help="이 서버들에만 배치한다(쉼표 구분). 비면 제한 없음")
    a.add_argument("--post")
    a.add_argument("--note", default="")
    a.add_argument("--priority", type=int, default=50)
    sub.add_parser("list")
    a = sub.add_parser("cancel")
    a.add_argument("id")
    a = sub.add_parser("hold")
    a.add_argument("server")
    a.add_argument("gpu")
    a.add_argument("--gb", type=float)
    a.add_argument("--label", default="manual")
    a = sub.add_parser("release")
    a.add_argument("server")
    a.add_argument("gpu")
    a = sub.add_parser("tick")
    a.add_argument("--keep-idle", action="store_true")
    a = sub.add_parser("daemon")
    a.add_argument("--interval", type=int, default=120)
    a.add_argument("--keep-idle", action="store_true")
    a.add_argument("--no-dispatch", action="store_true")
    sub.add_parser("status-json")
    args = p.parse_args()
    init()
    try:
        if args.cmd == "sync":
            sync_selected([args.server] if args.server else None)
        elif args.cmd == "doctor":
            doctor([args.server] if args.server else None)
        elif args.cmd == "add":
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.id):
                raise ValueError("invalid ID")
            if args.mem <= 0:
                raise ValueError("--mem must be positive")
            fetch()
            text = source_cfg(args.cfg)
            dataset = args.dataset or yaml.safe_load(text)["DATASET"]["NAME"]
            if args.post and not re.fullmatch(r"[A-Za-z0-9_-]+", args.post):
                raise ValueError("invalid post hook")
            if any(j["id"] == args.id for folder in ("queue", "running") for _, j in jobs(folder)):
                raise ValueError("duplicate ID")
            only = [s for s in args.only.split(",") if s]
            unknown = [s for s in only if s not in registry()]
            if unknown:
                raise ValueError(f"unknown server in --only: {unknown}")
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            job = {"id": args.id, "cfg": args.cfg, "mem": args.mem, "dataset": dataset,
                   "prefer": [s for s in args.prefer.split(",") if s], "only": only, "post": args.post,
                   "note": args.note, "priority": args.priority, "added": now(), "keep_hold": True}
            write_yaml(STATE / "queue" / f"{args.priority:04d}_{stamp}_{args.id}.yaml", job)
            log(f"queued {args.id}")
            print(f"queued {args.id}")
        elif args.cmd == "list":
            for folder in ("queue", "running"):
                print(folder + ":")
                for _, j in jobs(folder):
                    progress = ""
                    if folder == "running":
                        try:
                            progress = ssh(j["server"], f"grep 'Epoch \\[' {Q(j['log_path'])} | tail -1", check=False).stdout.strip()
                        except Exception:
                            progress = "unreachable"
                    print(f"  {j['id']} {j.get('server', '')} {j.get('gpu', '')} {j.get('start', '')} {progress}")
            print("recent:")
            recent = sorted(jobs("done") + jobs("failed"), key=lambda x: x[1].get("finished", ""), reverse=True)[:10]
            for _, j in recent:
                print(f"  {j['id']} {j.get('result', '')} rc={j.get('rc', '-')} {j.get('finished', '')}")
            print("leases:")
            for lease in lease_records():
                print(f"  {lease.get('owner', '')} {lease.get('host', '')} GPU {lease.get('gpu', '')} {lease.get('kind', '')} {lease.get('expires_at', '')}")
        elif args.cmd == "cancel":
            found = next(((p, j) for p, j in jobs("queue") if j["id"] == args.id), None)
            if not found:
                raise ValueError("queued ID not found (running jobs cannot be cancelled)")
            path, job = found
            job.update(result="failed", reason="cancelled", finished=now())
            write_yaml(STATE / "failed" / (args.id + ".yaml"), job)
            path.unlink()
            log(f"cancelled {args.id}")
        elif args.cmd == "hold":
            reg = registry()
            hold_gpu(args.server, args.gpu, reg[args.server], args.gb, args.label)
        elif args.cmd == "release":
            release_gpu(args.server, args.gpu)
        elif args.cmd == "tick":
            with (STATE / "tick.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                tick(args)
        elif args.cmd == "daemon":
            if args.interval <= 0:
                raise ValueError("interval must be positive")
            with (STATE / "daemon.pid").open("w") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("daemon already running")
                lock.write(str(os.getpid()) + "\n")
                lock.flush()
                while True:
                    start = time.monotonic()
                    try:
                        with (STATE / "tick.lock").open("w") as tick_lock:
                            fcntl.flock(tick_lock, fcntl.LOCK_EX)
                            tick(args)
                    except Exception as e:
                        log(f"daemon tick failed: {e}")
                    deadline = start + args.interval
                    while time.monotonic() < deadline:
                        time.sleep(min(60, max(0, deadline - time.monotonic())))
                        try:
                            check_handoffs()
                        except Exception as e:
                            log(f"handoff check failed: {e}")
        elif args.cmd == "status-json":
            print(json.dumps({name: [j for _, j in jobs(name)] for name in ("queue", "running", "done", "failed")} | {"slots": slots(), "leases": lease_records()}, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, KeyError, OSError, subprocess.TimeoutExpired, BlockingIOError) as e:
        print(f"labq: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
