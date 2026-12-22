# GPU 슬롯

확보한 GPU를 holder 프로세스가 메모리 점유로 유지하고, 대기 작업을 파일명 순서(FIFO)로 실행합니다. 작업이 끝나면 holder를 다시 띄웁니다.

```bash
bash scripts/gpu_slot/gpu_slot.sh start lab --gpu 0 --python /home/jemo/anaconda3/envs/MMSS_SAM/bin/python --hold-gb 20 --label lab
bash scripts/gpu_slot/gpu_slot.sh submit lab /path/to/job.sh --id train1
bash scripts/gpu_slot/gpu_slot.sh status lab
bash scripts/gpu_slot/gpu_slot.sh cancel lab 20261223120000000000000_train1.sh
bash scripts/gpu_slot/gpu_slot.sh stop lab
```

기본 상태 경로는 `~/gpu_slots/slot_<이름>/`이며 `SLOT_ROOT`로 바꿀 수 있습니다. GPU 인덱스와 `GPU-...` UUID를 그대로 전달합니다. `stop`은 실행 중인 작업이 있으면 거부하며, 강제 종료하려면 `stop lab --force`를 사용합니다.

`job.sh`는 슬롯 GPU가 이미 `CUDA_VISIBLE_DEVICES`에 설정된 상태에서 실행됩니다. 스크립트 안에서 저장소로 `cd`한 뒤 학습 명령을 실행하세요. 종료 코드 0은 `done/`, 그 외는 `failed/`에 기록되며 종료 후 다시 GPU를 점유합니다.

주의: holder는 GPU **메모리만 점유**합니다. 작업 스크립트에서 `CUDA_VISIBLE_DEVICES`를 다시 설정하지 마세요.

GPU 없는 자체 검사에는 `GPU_SLOT_HOLD_CMD='bash /path/to/fake-holder.sh'`를 `start` 전에 설정할 수 있습니다. 이 명령은 기본 `<python> gpu_hold.py ...` 대신 holder로 실행되며, 종료 시 SIGTERM을 처리해야 합니다.
