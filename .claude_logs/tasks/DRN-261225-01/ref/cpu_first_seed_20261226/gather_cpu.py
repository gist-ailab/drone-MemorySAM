# 따로 학습한 단독 모델(A · C)의 val 250장 클래스 logits 를 CPU 로 모아, 참고값 측정의 화소 자료(ref4_dump.npz)와 같은 형식의 자료 두 개를 만든다.
#   out4.npz : 기준 = 4센서 단일 패스 예측(ref 자료 그대로), 추가 = lidar_dinov3 · fused_other_seed(참고) + 단독 모델
#   outL.npz : 기준 = LiDAR 단독 DINOv3 예측(ref 자료의 full_lidar_dinov3 에서 유효 화소만), 추가 = 단독 모델
# python gather_cpu.py <ref4_dump.npz> <out4.npz> <outL.npz> <이름=last.pth> ...
import sys, time, numpy as np, torch
sys.path[:0] = ['.', 'semseg/models/sam2']
import tools.stack_complement as S
from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
torch.set_num_threads(4); torch.manual_seed(0)
ref, out4, outL = sys.argv[1:4]; specs = [a.split('=', 1) for a in sys.argv[4:]]
d = np.load(ref, allow_pickle=False); files = [str(f) for f in d['files']]; n = len(files); side = int(d['side']); s = int(d['px_stride'])
nv = d['nv']; off = np.concatenate([[0], np.cumsum(nv)]); vp = d['valid_pos']; y = d['y']
models, dcfg = [], None
for name, path in specs:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = StandaloneSparseSeg(ck['arm'], num_classes=ck.get('num_classes', 19)); m.load_state_dict(ck['state_dict']); m.eval(); models.append((name, m))
    assert dcfg is None or dcfg == ck['dataset_cfg'], '단독 모델들의 데이터 설정이 다르다'; dcfg = ck['dataset_cfg']
ds = S._make_dataset(dcfg, '/mnt/SSD2/dset/MUSES', side, 'val')
from pathlib import Path
assert [Path(f).stem for f in ds.files[:n]] == [Path(f).stem for f in files], '파일 목록이 참고 자료와 다르다'
full = {name: [] for name, _ in models}; t0 = time.time(); bad = 0
with torch.no_grad():
    for i in range(n):
        smp = ds[i]; x = smp[0][0][None].float(); yg = S.label_grid(torch.as_tensor(np.asarray(smp[1])).long(), s)
        v = (yg != 255).nonzero(as_tuple=False).squeeze(1).numpy()
        # 격자 정합 확인: 유효 화소 위치와 라벨이 참고 자료와 같아야 한다
        if not (np.array_equal(v, vp[off[i]:off[i + 1]]) and np.array_equal(yg.numpy()[v], y[off[i]:off[i + 1]])): bad += 1
        for name, m in models:
            full[name].append(S.grid_from_map(S._standalone_logits(m, x, side), s).half())
        if i % 25 == 0: print(f'{i}/{n} {time.time() - t0:.0f}s bad={bad}', flush=True)
assert bad == 0, f'격자가 참고 자료와 어긋난 영상 {bad}장'
full = {k: torch.stack(v).numpy() for k, v in full.items()}
common = {k: d[k] for k in ('y', 'nv', 'valid_pos', 'files', 'cell', 'side', 'px_stride')}
np.savez(out4, base=d['base'], full_lidar_dinov3=d['full_lidar_dinov3'], full_fused_other_seed=d['full_fused_other_seed'], **common, **{'full_' + k: v for k, v in full.items()})
Lg = d['full_lidar_dinov3']; baseL = np.concatenate([Lg[i][vp[off[i]:off[i + 1]]] for i in range(n)])
np.savez(outL, base=baseL, **common, **{'full_' + k: v for k, v in full.items()})
print('GATHER_CPU_DONE', {k: v.shape for k, v in full.items()}, f'{time.time() - t0:.0f}s', flush=True)
