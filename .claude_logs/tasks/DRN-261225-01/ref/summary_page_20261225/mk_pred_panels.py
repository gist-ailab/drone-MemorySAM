# 저장해 둔 화소 자료(ref4_dump.npz)로 예측 비교 그림을 만든다: RGB · 정답 · 4센서 예측 · LiDAR 단독 예측 · 누가 맞았나.
import sys, re, json, numpy as np
from PIL import Image
D = np.load('/mnt/SSD2/sparse_standalone_20261225/ref4_dump.npz', allow_pickle=False); OUT = '/home/jemo/.claude/jobs/f00bac8d/tmp/art/img/'
files = [str(f) for f in D['files']]; n = len(files); nv = D['nv']; off = np.concatenate([[0], np.cumsum(nv)]); vp = D['valid_pos']; y = D['y']; cell = [str(c) for c in D['cell']]
B = D['base']; G = 128
PAL = np.array([[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],[153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],[220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32]], np.uint8)
WHO = np.array([[212,216,221],[43,101,155],[255,175,61],[41,42,45]], np.uint8)   # 둘 다 맞음 · 4센서만 맞음 · LiDAR 단독만 맞음 · 둘 다 틀림
def grid(i, vals, fill=255):
    g = np.full(G * G, fill, np.int64); g[vp[off[i]:off[i + 1]]] = vals; return g.reshape(G, G)
stats = []; 
for i in range(n):
    sl = slice(off[i], off[i + 1]); b = B[sl].argmax(1); l = D['full_lidar_dinov3'][i][vp[sl]].argmax(1); yy = y[sl]
    br, lr = b == yy, l == yy; stats.append(dict(i=i, cell=cell[i], n=int(nv[i]), both=int((br & lr).sum()), base_only=int((br & ~lr).sum()), lidar_only=int((~br & lr).sum()), none=int((~br & ~lr).sum())))
tot = {k: sum(s[k] for s in stats) for k in ('n', 'both', 'base_only', 'lidar_only', 'none')}
def frac(sel):
    t = {k: sum(s[k] for s in stats if sel(s)) for k in ('n', 'both', 'base_only', 'lidar_only', 'none')}; return {k: round(100 * t[k] / t['n'], 2) for k in ('both', 'base_only', 'lidar_only', 'none')}
summary = {'all': frac(lambda s: True), 'day': frac(lambda s: s['cell'].endswith('day')), 'night': frac(lambda s: s['cell'].endswith('night'))}
# 고르는 규칙(결과를 보기 전에 정함): ① 밤 영상 중 "LiDAR 단독만 맞음" 화소 비율이 가장 큰 것 ② 낮 영상 중 같은 기준 ③ 4센서 화소 정확도가 중앙값인 영상 ④ 4센서 화소 정확도가 가장 낮은 영상 ⑤ "4센서만 맞음" 비율이 가장 큰 영상
acc = lambda s: (s['both'] + s['base_only']) / s['n']; lo = lambda s: s['lidar_only'] / s['n']; bo = lambda s: s['base_only'] / s['n']
night = [s for s in stats if s['cell'].endswith('night')]; day = [s for s in stats if s['cell'].endswith('day')]
pick = [('night_lidar', max(night, key=lo)), ('day_lidar', max(day, key=lo)), ('median', sorted(stats, key=acc)[n // 2]), ('worst', min(stats, key=acc)), ('base_only', max(stats, key=bo))]
meta = []
for tag, s in pick:
    i = s['i']; sl = slice(off[i], off[i + 1]); gt = grid(i, y[sl]); b = grid(i, B[sl].argmax(1)); l = grid(i, D['full_lidar_dinov3'][i][vp[sl]].argmax(1))
    rows = np.where((gt != 255).any(1))[0]; r0, r1 = rows.min(), rows.max() + 1
    def col(m): 
        im = np.zeros((G, G, 3), np.uint8); ok = m != 255; im[ok] = PAL[m[ok]]; return im[r0:r1]
    who = np.full((G, G), 255, np.int64); ok = gt != 255; br, lr = (b == gt) & ok, (l == gt) & ok
    who[ok] = 3; who[br & lr] = 0; who[br & ~lr] = 1; who[~br & lr & ok] = 2
    wim = np.full((G, G, 3), 255, np.uint8); wim[who != 255] = WHO[who[who != 255]]; wim = wim[r0:r1]
    up = lambda a: Image.fromarray(a).resize((a.shape[1] * 4, a.shape[0] * 4), Image.NEAREST)
    up(col(gt)).save(f'{OUT}pred_{tag}_gt.png'); up(col(b)).save(f'{OUT}pred_{tag}_fused.png'); up(col(l)).save(f'{OUT}pred_{tag}_lidar.png'); up(wim).save(f'{OUT}pred_{tag}_who.png')
    rgb = Image.open(files[i].replace('/home/ailab/workspace/jemo_maeng/dset/MUSES', '/mnt/SSD2/dset/MUSES') if not files[i].startswith('/mnt/SSD2') else files[i]).convert('RGB').resize((512, 288), Image.BICUBIC); rgb.save(f'{OUT}pred_{tag}_rgb.jpg', quality=82)
    meta.append(dict(tag=tag, cell=s['cell'], acc_fused=round(100 * acc(s), 1), both=round(100 * s['both'] / s['n'], 1), base_only=round(100 * bo(s), 1), lidar_only=round(100 * lo(s), 1), none=round(100 * s['none'] / s['n'], 1)))
json.dump({'summary': summary, 'picked': meta}, open(OUT + '../pred_meta.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps({'summary': summary, 'picked': meta}, ensure_ascii=False)); print('파일 경로 예', files[0][:60])
