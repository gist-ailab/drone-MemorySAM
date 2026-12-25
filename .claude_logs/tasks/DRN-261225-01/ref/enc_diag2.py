# L2(LiDAR 단독 + 전용 인코더) 체크포인트 진단. 사용: enc_diag.py <score|probe> <cfg> <ckpt> <root> <out.json> <side>
import sys, json, copy, yaml, torch, random, numpy as np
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
net = V.load_model(cfg, Path(ck), dev).eval(); enc = net.encoder; inj = enc.sparse_inject
tf = lambda: get_val_augmentation([side, side], dataset_cfg=D)
NC = 19
def miou(c): return 100 * float(np.nanmean([c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i]) for i in range(NC)]))
def add(c, g, p): c += np.bincount((g * NC + p).cpu().numpy(), minlength=NC * NC).reshape(NC, NC)
def load(ds, i):
    s = ds[i]; return [t[None].float().to(dev) for t in s[0]], torch.as_tensor(np.asarray(s[1])).long().to(dev)
orig = inj.encode; st = {'m': 'on', 'prev': None, 'T': None}
def encode(x, mi, hw):
    T = orig(x, mi, hw); st['T'] = T; m = st['m']
    if m == 'swap': return st['prev']
    if m == 'mean': return T.mean((2, 3), keepdim=True).expand_as(T)
    return T
inj.encode = encode; oi = inj.inject; k = {'v': 1.0}
inj.inject = lambda X, mi, s, T: X + k['v'] * (oi(X, mi, s, T) - X)
B = {}; blocks = enc.backbone.blocks
def mk(j):
    def h(_m, _i, o): B[j] = (o[0] if isinstance(o, tuple) else o)[0]
    return h
WANT = [6, 7, 9, 12, 13, 15, 18, 19, 21, 24]
for j in WANT: blocks[j - 1].register_forward_hook(mk(j))
def run(x, m, s=1.0):
    st['m'] = 'on' if m == 'off' else m; enc._sparse_skip = (m == 'off'); k['v'] = s
    L = net(x, multimask_output=True)[0]; n = (side // 16) ** 2
    enc._sparse_skip = False; k['v'] = 1.0
    return L[0], {j: B[j][-n:].float() for j in WANT}
R = {'side': side}
with torch.no_grad():
    if mode == 'score':
        ds = MUSES(root, 'val', tf(), D['MODALS']); N = len(ds)
        A = {'on': ('on', 1), 'off': ('off', 1), 'swap': ('swap', 1), 'mean': ('mean', 1), 'x3': ('on', 3.), 'x10': ('on', 10.)}
        C = {a: np.zeros((NC, NC), np.int64) for a in A}; ag = {a: 0. for a in A}; w2r = r2w = w2w = 0; tot = 0
        rel = {j: [] for j in WANT}; order = list(range(N)); random.shuffle(order)
        x0, _ = load(ds, order[-1]); run(x0, 'on'); st['prev'] = st['T'].clone(); on_rel = []
        for n, i in enumerate(order):
            x, g = load(ds, i); P = {}
            L, F1 = run(x, 'on'); cur = st['T'].clone(); P['on'] = L
            L, F0 = run(x, 'off'); P['off'] = L
            for a in ('swap', 'mean', 'x3', 'x10'): P[a] = run(x, *A[a])[0]
            st['prev'] = cur; v = g != 255
            for j in WANT:
                d = F1[j] - F0[j]; c = F0[j] - F0[j].mean(0); sd = c.std(0).clamp_min(1e-6)
                rel[j].append((d.norm() / F0[j].norm(), d.norm() / c.norm(), (d / sd).pow(2).mean().sqrt()))
            P = {a: (F.interpolate(p[None].float(), g.shape, mode='bilinear', align_corners=False)[0] if p.shape[-2:] != g.shape else p).argmax(0) for a, p in P.items()}
            for a in A: add(C[a], g[v], P[a][v]); ag[a] += (P[a][v] == P['on'][v]).float().mean().item()
            o, f = P['on'][v], P['off'][v]; gv = g[v]; tot += len(gv)
            w2r += ((f != gv) & (o == gv)).sum().item(); r2w += ((f == gv) & (o != gv)).sum().item(); w2w += ((f != o) & (f != gv) & (o != gv)).sum().item()
            if n % 50 == 49 or n == N - 1:
                R.update(n=n + 1, miou={a: round(miou(C[a]), 2) for a in A}, agree={a: round(100 * ag[a] / (n + 1), 2) for a in A},
                    rel={j: [round(float(z), 4) for z in torch.tensor(rel[j]).mean(0)] for j in WANT},
                    fixed=round(100 * w2r / tot, 3), broken=round(100 * r2w / tot, 3), wrong2wrong=round(100 * w2w / tot, 3))
                json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R), flush=True)
    else:
        pe = {}; enc.backbone.patch_embed.register_forward_hook(lambda m, i, o: pe.update(o=o.reshape(1, -1, o.shape[-1])[0] if o.shape[-1] == 1024 else o[0].flatten(1).T))
        stat = []
        rnd = _SparseEncoder(32, 256).to(dev).eval(); h = side // 16
        def collect(sp, n):
            ds = MUSES(root, sp, tf(), D['MODALS']); Z = {}; Y = []
            for i in random.sample(range(len(ds)), n):
                x, g = load(ds, i); _, F1 = run(x, 'on'); T = st['T'][0].flatten(1).T.float(); _, F0 = run(x, 'off')
                H = F.one_hot(torch.where(g == 255, NC, g), NC + 1).permute(2, 0, 1)[None].float(); H = F.adaptive_avg_pool2d(H, h)[0].flatten(1).T
                y = H[:, :NC].argmax(1); ok = H[:, NC] < .5; q = {'enc': T, 'enc_rand': rnd(x[0], (h, h))[0].flatten(1).T.float()}
                q['b6_off'] = F0[6]; q['patch'] = pe['o'].float(); q['raw'] = F.pixel_unshuffle(x[0], 16)[0].flatten(1).T.float()
                c = T - T.mean(0); e = torch.linalg.svdvals(c)**2; p = e / e.sum(); stat.append((T.mean(0).norm().item()**2 * len(T) / T.norm().item()**2, torch.exp(-(p * (p + 1e-12).log()).sum()).item(), (T.abs().amax(0) < 1e-3).float().mean().item()))
                for a, t in q.items(): Z.setdefault(a, []).append(t[ok].half().cpu())
                Y.append(y[ok].cpu())
            return {a: torch.cat(t) for a, t in Z.items()}, torch.cat(Y)
        Xt, yt = collect('train', 100); Xv, yv = collect('val', 100)
        R['stat_const_share_effrank_dead'] = torch.tensor(stat).mean(0).tolist(); print(R, flush=True)
        for a in ('b6_off', 'patch'): Xt[a + '+enc'] = torch.cat([Xt[a], Xt['enc']], 1); Xv[a + '+enc'] = torch.cat([Xv[a], Xv['enc']], 1)
        yt, yv = yt.to(dev), yv.to(dev); R.update(tokens=[len(yt), len(yv)], probe={})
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
