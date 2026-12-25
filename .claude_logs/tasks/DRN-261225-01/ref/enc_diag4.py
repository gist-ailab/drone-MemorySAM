# 4센서 + 센서별 인코더 체크포인트 진단. enc_diag4.py <score|probe> <cfg> <ckpt> <root> <out.json> <side>
import sys, json, yaml, torch, random, numpy as np
from pathlib import Path
sys.path[:0] = ['.', 'semseg/models/sam2']
import torch.nn.functional as F, val as V
from semseg.datasets.muses import MUSES
from semseg.augmentations_mm import get_val_augmentation
from semseg.models.reliadino.sparse_inject import _SparseEncoder
mode, cfgp, ck, root, out, side = sys.argv[1:7]; side = int(side)
cfg = yaml.safe_load(open(cfgp)); cfg['MODEL']['RESUME_ENABLE'] = False; D = cfg['DATASET']
D.get('PHYSAUG', {}) and D['PHYSAUG'].update(ENABLE=False)
dev = torch.device('cuda'); V.setup_cudnn(); torch.manual_seed(0); random.seed(0)
net = V.load_model(cfg, Path(ck), dev).eval(); enc = net.encoder; inj = enc.sparse_inject; MO = list(D['MODALS']); SP = list(inj.modal_indices)
print('MODALS', MO, 'sparse', SP, 'gamma', {k: round(g.abs().mean().item(), 4) for k, g in inj.gammas.items()}, flush=True)
NC = 19
def miou(c): return 100 * float(np.nanmean([c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i]) for i in range(NC)]))
def add(c, g, p): c += np.bincount((g * NC + p).cpu().numpy(), minlength=NC * NC).reshape(NC, NC)
def load(ds, i):
    s = ds[i]; return [t[None].float().to(dev) for t in s[0]], torch.as_tensor(np.asarray(s[1])).long().to(dev)
orig = inj.encode; st = {'m': 'on', 'prev': {}, 'T': {}, 'mi': 0}
def encode(x, mi, hw):
    T = orig(x, mi, hw); st['T'][mi] = T
    if st['m'] == 'swap': return st['prev'][mi]
    if st['m'] == 'mean': return T.mean((2, 3), keepdim=True).expand_as(T)
    return T
inj.encode = encode; fo = enc.forward
def fwd(x, mi, *a, **k): st['mi'] = int(mi); return fo(x, mi, *a, **k)
enc.forward = fwd; WANT = [6, 9, 12, 15, 18, 24]; B = {}; n = (side // 16) ** 2
def mk(j):
    def h(_m, _i, o): B[(st['mi'], j)] = (o[0] if isinstance(o, tuple) else o)[0][-n:].float()
    return h
for j in WANT: enc.backbone.blocks[j - 1].register_forward_hook(mk(j))
def run(x, m):
    st['m'] = 'on' if m == 'off' else m; enc._sparse_skip = (m == 'off'); B.clear()
    L = net(x, multimask_output=True)[0][0]; enc._sparse_skip = False; return L, dict(B)
R = {'side': side}
with torch.no_grad():
    if mode == 'score':
        ds = MUSES(root, 'val', get_val_augmentation([side, side], dataset_cfg=D), MO); N = len(ds); A = ['on', 'off', 'swap', 'mean']
        C = {a: np.zeros((NC, NC), np.int64) for a in A}; ag = {a: 0. for a in A}; rel = {}; order = list(range(N)); random.shuffle(order)
        x0, _ = load(ds, order[-1]); run(x0, 'on'); st['prev'] = {k: t.clone() for k, t in st['T'].items()}
        for c, i in enumerate(order):
            x, g = load(ds, i); P = {}; P['on'], F1 = run(x, 'on'); cur = {k: t.clone() for k, t in st['T'].items()}; P['off'], F0 = run(x, 'off')
            for a in ('swap', 'mean'): P[a] = run(x, a)[0]
            st['prev'] = cur; v = g != 255
            for mi in SP:
                for j in WANT: rel.setdefault(f'{MO[mi]}_{j}', []).append(((F1[(mi, j)] - F0[(mi, j)]) / F0[(mi, j)].std(0).clamp_min(1e-6)).pow(2).mean().sqrt().item())
            P = {a: (F.interpolate(p[None].float(), g.shape, mode='bilinear', align_corners=False)[0] if p.shape[-2:] != g.shape else p).argmax(0) for a, p in P.items()}
            for a in A: add(C[a], g[v], P[a][v]); ag[a] += (P[a][v] == P['on'][v]).float().mean().item()
            if c % 50 == 49 or c == N - 1:
                R.update(n=c + 1, miou={a: round(miou(C[a]), 2) for a in A}, agree={a: round(100 * ag[a] / (c + 1), 2) for a in A}, rel={k: round(float(np.mean(t)), 3) for k, t in rel.items()})
                json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R), flush=True)
    else:
        rnd = _SparseEncoder(32, 256).to(dev).eval(); h = side // 16; er = {}
        def collect(sp, m):
            ds = MUSES(root, sp, get_val_augmentation([side, side], dataset_cfg=D), MO); Z = {}; Y = []
            for i in random.sample(range(len(ds)), m):
                x, g = load(ds, i); _, F1 = run(x, 'on'); T = {k: t[0].flatten(1).T.float() for k, t in st['T'].items()}; _, F0 = run(x, 'off')
                H = F.one_hot(torch.where(g == 255, NC, g), NC + 1).permute(2, 0, 1)[None].float(); H = F.adaptive_avg_pool2d(H, h)[0].flatten(1).T
                y = H[:, :NC].argmax(1); ok = H[:, NC] < .5
                for mi in SP:
                    a = MO[mi]; e = torch.linalg.svdvals(T[mi] - T[mi].mean(0)) ** 2; p = e / e.sum(); er.setdefault(a, []).append(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
                    q = {'raw': F.pixel_unshuffle(x[mi], 16)[0].flatten(1).T, 'rand': rnd(x[mi], (h, h))[0].flatten(1).T, 'enc': T[mi], 'b6_off': F0[(mi, 6)], 'b6_on': F1[(mi, 6)], 'b24_off': F0[(mi, 24)], 'b24_off+enc': torch.cat([F0[(mi, 24)], T[mi]], 1)}
                    for b, t in q.items(): Z.setdefault(f'{a}/{b}', []).append(t[ok].half().cpu())
                Y.append(y[ok].cpu())
            return {a: torch.cat(t) for a, t in Z.items()}, torch.cat(Y)
        Xt, yt = collect('train', 100); Xv, yv = collect('val', 100); yt, yv = yt.to(dev), yv.to(dev)
        R.update(effrank={a: round(float(np.mean(t)), 1) for a, t in er.items()}, probe={}); print(R, flush=True)
        for a in Xt:
            res = []
            for seed in range(2):
                torch.manual_seed(seed); X = Xt[a].to(dev); Xe = Xv[a].to(dev); mu, sd = X.float().mean(0), X.float().std(0).clamp_min(1e-4)
                lin = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, NC)).to(dev); op = torch.optim.AdamW(lin.parameters(), 1e-3, weight_decay=1e-2); S = 2000; sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, S)
                with torch.enable_grad():
                    for _ in range(S):
                        ix = torch.randint(len(X), (8192,), device=dev); l = F.cross_entropy(lin((X[ix].float() - mu) / sd), yt[ix]); op.zero_grad(); l.backward(); op.step(); sch.step()
                p = torch.cat([lin((c.float() - mu) / sd).argmax(1) for c in Xe.split(65536)]); c = np.zeros((NC, NC), np.int64); add(c, yv, p); res.append(miou(c))
            R['probe'][a] = [round(float(np.mean(res)), 2), round(float(np.std(res)), 2)]; print(a, R['probe'][a], flush=True); json.dump(R, open(out, 'w'), indent=1)
print('DIAG_DONE', flush=True)
