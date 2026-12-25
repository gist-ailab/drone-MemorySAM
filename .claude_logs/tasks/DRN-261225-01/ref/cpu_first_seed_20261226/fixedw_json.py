# 고정 비중 덧셈(학습 없음)과 "화소마다 맞는 쪽을 고르는" 상한을 json 으로 남긴다. python fixedw_json.py <dump.npz> <out.json>
import sys, json, numpy as np, torch
torch.set_num_threads(2); NC = 19
d = np.load(sys.argv[1], allow_pickle=False); B = torch.from_numpy(d['base'].astype(np.float32)); y = torch.from_numpy(d['y'].astype(np.int64))
nv = d['nv']; n = len(nv); off = np.concatenate([[0], np.cumsum(nv)]); vp = torch.from_numpy(d['valid_pos'].astype(np.int64)); img = np.repeat(np.arange(n), nv)
tod = np.array([str(c).split('_')[1] for c in d['cell']])[img]; night = torch.from_numpy(tod == 'night'); day = ~night
def miou(p, m=None):
    yy, pp = (y, p) if m is None else (y[m], p[m]); c = np.bincount((yy * NC + pp).numpy(), minlength=NC * NC).reshape(NC, NC)
    return float(np.nanmean([c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i]) for i in range(NC)]) * 100)
raw = B.argmax(1); r0 = {'all': miou(raw), 'day': miou(raw, day), 'night': miou(raw, night)}; R = {'raw': {k: round(v, 2) for k, v in r0.items()}, 'px_acc': round(float((raw == y).float().mean()) * 100, 2), 'extras': {}}
for name in [k[5:] for k in d.files if k.startswith('full_')]:
    F = torch.from_numpy(d['full_' + name].astype(np.float32)); E = torch.cat([F[i][vp[off[i]:off[i + 1]]] for i in range(n)]); e = E.argmax(1); bw = raw != y
    o = torch.where(raw == y, raw, e)
    R['extras'][name] = {
        'alone': {'all': round(miou(e), 2), 'day': round(miou(e, day), 2), 'night': round(miou(e, night), 2)}, 'alone_px_acc': round(float((e == y).float().mean()) * 100, 2),
        'base_wrong_extra_right': round(float((e[bw] == y[bw]).float().mean()), 4), 'base_right_extra_wrong': round(float((e[~bw] != y[~bw]).float().mean()), 4),
        'who': {'both': round(float(((raw == y) & (e == y)).float().mean()) * 100, 2), 'base_only': round(float(((raw == y) & (e != y)).float().mean()) * 100, 2),
                'extra_only': round(float(((raw != y) & (e == y)).float().mean()) * 100, 2), 'none': round(float(((raw != y) & (e != y)).float().mean()) * 100, 2)},
        'fixed_w': {str(w): {'all': round(miou((B + w * E).argmax(1)) - r0['all'], 2), 'night': round(miou((B + w * E).argmax(1), night) - r0['night'], 2)} for w in (0.1, 0.25, 0.5, 1.0, 2.0)},
        'oracle': {'all': round(miou(o) - r0['all'], 2), 'day': round(miou(o, day) - r0['day'], 2), 'night': round(miou(o, night) - r0['night'], 2)}}
    print(name, json.dumps(R['extras'][name], ensure_ascii=False), flush=True)
json.dump(R, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1); print('FIXEDW_DONE', R['raw'], flush=True)
