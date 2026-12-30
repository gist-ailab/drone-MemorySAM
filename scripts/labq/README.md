# labq — 허브 GPU 작업 큐

허브에서 실행하는 Python 3 CLI입니다. 의존성은 PyYAML뿐입니다. 실제 서버 사용 전 `python3 scripts/labq/labq.py doctor`로 `servers.yaml`의 경로, GPU UUID/인덱스, 데이터셋, Python 환경을 확인하세요.

```bash
python3 scripts/labq/labq.py sync
python3 scripts/labq/labq.py add --cfg configs/levine-example.yaml --id EXP-001 --mem 24 --prefer yeon,levine
# --prefer 는 순서만 정한다. GPU 종류를 맞춰야 하는 짝 비교는 --only 로 서버를 고정한다
python3 scripts/labq/labq.py add --cfg configs/example.yaml --id EXP-002 --mem 24 --only drone-demo
python3 scripts/labq/labq.py list
python3 scripts/labq/labq.py tick
python3 scripts/labq/labq.py daemon --interval 120
python3 scripts/labq/labq.py status-json
```

`--cfg`는 `origin/develop`에 있는 상대 경로여야 합니다. 데이터셋은 기본적으로 config의 `DATASET.NAME`을 읽습니다. `--dataset`, `--post`, `--priority`, `--note`를 지정할 수 있습니다. `cancel ID`는 대기 중인 작업만 취소합니다.

상태는 `$LABQ_STATE`(기본 `~/.local/state/labq`)의 `queue/`, `running/`, `done/`, `failed/`, `slots.yaml`, `labq.log`에 남습니다. `LABQ_SERVERS`로 레지스트리를 바꿀 수 있습니다. `tick`은 중복 실행을 잠금으로 막습니다. 데몬은 `daemon.pid`를 쓰고 두 번째 인스턴스를 거부합니다.

GPU는 허용 목록 안에서 메모리 사용량 4096 MiB 이하와 사용률 10% 이하(남의 프로세스는 GPU 당 합 4 GiB 이하면 무시, user 2026-12-23)를 180초 간격으로 두 번 확인한 뒤 선택합니다. 우리 홀더는 작업에 우선 양보합니다. 더미 점유(gpu_hold)는 lab-queue 가 계산한 목록(`lab-queue secure status` 의 slots·keep, SPEC-queue §20)으로만 잡고 놓습니다. GPU 확보 버튼이 꺼지면 모두 놓고, 조회가 실패하면 새로 잡지 않습니다. labq 자기 대기열 때문에 잡거나 작업 종료 직후 다시 잡는 동작은 없습니다. `hold SERVER GPU [--gb N]`와 `release SERVER GPU`는 수동 홀더 관리입니다.

작업 config는 서버 경로에 맞게 `SAVE_DIR`, `DATASET.ROOT`, `TEST.FILE`만 파생합니다. 새 파생 config는 허브의 `develop` 체크아웃에서 커밋하고 `origin`과 `gist`의 `develop`에 푸시한 뒤 코드 스냅샷을 전송합니다. 서버의 `code/<sha12>`는 실행 중 바꾸지 않고 작업별 `jobs/<ID>/repo` 복사본에서 학습합니다. 실행 로그와 상태는 서버의 `jobs/<ID>/`에 남습니다.

알림은 데스크톱, ntfy, lab-inbox로 보냅니다. ntfy는 권한 600인 `~/.config/lab-status/ntfy.env`의 `NTFY_URL`과 선택적 `NTFY_TOKEN`을 읽습니다. lab-inbox 대상 저장소는 `LABQ_INBOX_REPO`로 지정할 수 있습니다. 유휴 홀더 재알림 간격은 `LABQ_IDLE_RENOTIFY_MIN`(기본 60분)입니다.

오프라인 검증: `bash tools/smoke_labq.sh`. 테스트 전용 `LABQ_NO_GIT=1`은 Git 전송을 생략하고 작업 트리 tar를 사용합니다. `LABQ_SSH`, `LABQ_NVSMI`, `LABQ_NOTIFY_CMD`로 테스트 명령과 GPU 출력, 알림 수신기를 바꿀 수 있습니다.
