append-only, 최신이 아래. 수치는 결과 파일 경로로.

| 날짜 | 작업·실행 | 결과 파일 경로 | 메모 |
| --- | --- | --- | --- |
| 2026-12-17 | 시드 20260821 의 legal v2 평가(manager, amphibious-demo) | `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/sga_arms_amph_20261217/sgaPrivB_s821/legal/`(legalv2_test.log · legalv2_val.log · evalcfg.yaml · chain.log), 체크포인트 `epoch35_66.03_top1_checkpoint.pth`(md5 8913939734d94b32ae4e0fc49b8469b0) = `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/ckpts/amph_sga_arms_20261217/b200_deliver_rgbdel_P46_c3only_seed20260821_screen40_A2L9sgaPrivB_1gpu/DELIVER_ReliaDINO-ViTB16_idel/` | 아래 표 |

## 2026-12-17 첫 시드(20260821) — manager 보고를 method 세션("mmsam \| manuscript discussion")이 기록

| 판(DELIVER ViT-B, 시드 20260821, 학습기 val-best, legal v2 @1024) | test | val | 단일 패스 대비 |
|---|---|---|---|
| 단일 패스(어댑터 없음, DRN-261207-01) | 54.88 | 64.20 | — |
| P 팔(SelfB: 곁가지 없이 자기 특징으로 볼 자리를 정함, DRN-261210-02) | 54.89 | 64.65 | +0.01 / +0.45 |
| S 팔(곁가지가 모든 센서를 섞어 만든 구조 특징으로 한 벌의 안내를 공유, DRN-261210-02) | 55.76 | 66.46 | +0.88 / +2.26 |
| S-전용 팔(PrivB: 센서마다 자기 stem 만으로 자기 안내, DRN-261214-01) | 56.26 | 66.82 | +1.38 / +2.62 |

- 출처: manager 보고(inbox method `20261217-180055-note-010a436c` = S-전용 팔, SendMessage 12-17 18시대 = P 팔). 이 세션이 NAS 보관본에서 다시 확인했다(12-17 저녁): S-전용 팔 `[SGA] guide=side_private … params=1,101,664`, `missing=0 unexpected=0`, test 1897장 mIoU 56.26, val 2005장 mIoU 66.82. P 팔 `[SGA] guide=self … params=892,912`, `missing=0 unexpected=0`, test 54.89, val 64.65. 두 팔 모두 legal v2(nearest-exact), 평가 config 의 EVAL.IMAGE_SIZE 1024.
- P 팔의 원본: `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/sga_arms_amph_20261217/sgaSelfB_s821/legal/`, 체크포인트 `epoch35_64.15_top1_checkpoint.pth`(md5 f091383a8b3f4b50650aca218a51f7e2). 두 팔 공통 체인 로그 `/drone_nas/drone/personal/jemo_maeng/src/Project/drone/drone-MemorySAM/analysis_logs/sga_arms_amph_20261217/chain.log`. 단일 패스와 S 팔의 값은 DRN-261214-01 등록 때의 기준선 칸에 적힌 값이고 이번에 다시 읽지 않았다.
- 둘째 시드: S-전용 팔의 시드 20260902 는 12-15 에 대기열에서 빠져 있었고, manager 가 12-17 저녁에 drone-demo 대기열에 다시 넣었다(처음부터 학습, 12-18 00시대 시작 예정, 약 13시간). 강건 축은 두 팔 모두 아직 재지 않았다.
- 첫 시드의 읽기(판정 아님): S − P = test +0.87 · val +1.81(곁가지 안내의 몫), S − S전용 = test −0.50 · val −0.36(센서 간 공유의 몫). DRN-261214-01 의 "두 시드 모두 양수" 조건은 val 축에서는 이미 성립할 수 없다. 강건 축(결측 15조합 test, 단일 센서 결측, 부분 결측 r=0.5)과 둘째 시드(20260902)가 남았다. ViT-B 의 시드 간 차이가 val 1.0 · test 0.8 이라 1시드의 0.4 ~ 0.5 차이는 방향의 근거가 되지 못한다.
