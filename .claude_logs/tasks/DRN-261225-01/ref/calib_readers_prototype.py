# [DRN-261225-01] 다시 읽기 도구 보정(오프라인, CPU). 입력 = stack_complement.py --dump 의 npz.
# 읽기 방식마다 (같은 영상의 추가 출력) · (정보 없는 대조) 를 붙였을 때의 mIoU 차이를 원래 argmax 기준으로 잰다.
#   raw   : 기준 logits 의 argmax(학습 없음)
#   cls   : out_c = B_c + a_c * z(E)_c            (파라미터 19)
#   gate  : out_c = B_c + w(m) * a_c * z(E)_c    (19+2, 기준이 확신 없을 때만 추가 증거를 씀)
#   lin   : out   = B + W z(E) (+ b)              (19x19 [+19])
#   mlpres: out   = B + MLP([z(B), z(E)]), 마지막 층 0 초기화
#   mlp   : out   = MLP([z(B), z(E)])  (v1, 기준 logits 를 고정하지 않음)
# 겹: image = 영상 단위(v1), rec = 녹화 단위. 대조: same_cell = 같은 조건 칸의 다음 영상(v1), other_rec = 다른 녹화의 영상, shuffled = 다른 녹화 + 격자 위치 섞음.
import sys, json, re, time, random, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--out', required=True)
ap.add_argument('--readers', default='cls,lin,mlpres,mlp'); ap.add_argument('--folds', default='rec,image'); ap.add_argument('--nulls', default='other_rec,same_cell,shuffled')
ap.add_argument('--k', type=int, default=5); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--raw', action='store_true', help='오프셋 읽기(one·cls·gate·gate2·linw)에서 추가 logits 를 표준화하지 않고 그대로 쓴다')
ap.add_argument('--train-px', type=int, default=400000); ap.add_argument('--wd', type=float, default=1e-2); ap.add_argument('--extras', default='')
args = ap.parse_args(); torch.set_num_threads(args.threads); NC = 19
d = np.load(args.npz, allow_pickle=False); files = [str(f) for f in d['files']]; n = len(files); nv = d['nv']; cell = [str(c) for c in d['cell']]
B = torch.from_numpy(d['base'].astype(np.float32)); y = torch.from_numpy(d['y'].astype(np.int64)); vp = torch.from_numpy(d['valid_pos'].astype(np.int64))
off = np.concatenate([[0], np.cumsum(nv)]); img = np.repeat(np.arange(n), nv)
rec = [re.search(r'(REC\d+)', f.split('/')[-1]).group(1) for f in files]; tod = np.array([c.split('_')[1] for c in cell])
names = [k[5:] for k in d.files if k.startswith('full_')]
if args.extras: names = [x for x in names if x in args.extras.split(',')]
print('영상', n, '화소', len(y), '녹화', len(set(rec)), '추가', names, flush=True)
def folds_image(seed=0):
    f = {}; 
    for c in sorted(set(cell)):
        fs = sorted(files[i] for i in range(n) if cell[i] == c); random.Random(seed).shuffle(fs)
        for j, x in enumerate(fs): f[x] = j % args.k
    return np.array([f[x] for x in files])
def folds_rec(seed=0):
    f = {}
    for c in sorted(set(cell)):
        rs = sorted({rec[i] for i in range(n) if cell[i] == c}); random.Random(seed).shuffle(rs)
        for j, r in enumerate(rs): f.setdefault(r, j % args.k)
    return np.array([f[r] for r in rec])
def partner(kind, seed=0):
    rng = random.Random(seed); p = []
    for i in range(n):
        if kind == 'same_cell':
            c = [j for j in range(n) if cell[j] == cell[i]]; c = sorted(c, key=lambda j: files[j]); random.Random(seed).shuffle(c); p.append(c[(c.index(i) + 1) % len(c)])
        else:
            c = [j for j in range(n) if cell[j] == cell[i] and rec[j] != rec[i]] or [j for j in range(n) if tod[j] == tod[i] and rec[j] != rec[i]]
            p.append(rng.choice(c))
    return p
def conf(yy, pp): return np.bincount((yy * NC + pp).numpy(), minlength=NC * NC).reshape(NC, NC)
def ious(c): return np.array([c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i]) for i in range(NC)]) * 100
def summarize(pred):
    m = {'all': np.ones(len(y), bool), 'day': tod[img] == 'day', 'night': tod[img] == 'night'}
    r = {k: float(np.nanmean(ious(conf(y[torch.from_numpy(v)], pred[torch.from_numpy(v)])))) for k, v in m.items()}
    r['per_class'] = ious(conf(y, pred)).tolist(); return r
def extra_px(name, kind):
    Fz = torch.from_numpy(d['full_' + name].astype(np.float32))          # (n, G, 19)
    if kind == 'same': src = list(range(n))
    else: src = partner('same_cell' if kind == 'same_cell' else 'other_rec')
    out = []
    g = torch.Generator().manual_seed(0)
    for i in range(n):
        pos = vp[off[i]:off[i + 1]]
        if kind == 'shuffled': pos = pos[torch.randperm(len(pos), generator=g)]      # 유효 위치 안에서 섞어 위치 대응을 없앤다
        out.append(Fz[src[i]][pos])
    return torch.cat(out)
def fit_predict(reader, E, fold, seed):
    torch.manual_seed(seed); pred = torch.empty(len(y), dtype=torch.long); fpx = fold[img]
    for f in range(args.k):
        tr = torch.from_numpy(np.where(fpx != f)[0]); te = torch.from_numpy(np.where(fpx == f)[0])
        if len(te) == 0: continue
        if reader == 'wsel':
            # 학습 없음: 비중 w 를 격자에서 고른다. 학습 겹의 mIoU 가 가장 높은 w(동률이면 작은 쪽)를 골라 남은 겹에 적용한다. 0 이 들어 있어 도움이 안 되면 기준 그대로다.
            best, bw = -1.0, 0.0
            for w in WGRID:
                m = float(np.nanmean(ious(conf(y[tr], (B[tr] + w * E[tr]).argmax(1)))))
                if m > best + 1e-9: best, bw = m, w
            pred[te] = (B[te] + bw * E[te]).argmax(1); WPICK.append(bw); continue
        if len(tr) > args.train_px: tr = tr[torch.randperm(len(tr))[:args.train_px]]
        Bt, yt = B[tr], y[tr]; Et = None if E is None else E[tr]
        if E is not None:
            if args.raw and reader in ('one', 'cls', 'gate', 'gate2', 'linw', 'mix', 'mixc'): mu, sd = torch.zeros(NC), torch.ones(NC)     # 그대로(보정된 logits 의 클래스 사전 확률을 지우지 않는다)
            else: mu, sd = Et.mean(0), Et.std(0).clamp_min(1e-4)
            Et = (Et - mu) / sd
        mb, sb = Bt.mean(0), Bt.std(0).clamp_min(1e-4)
        if reader == 'mix':
            P = [nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))]; fwd = lambda b, e: P[0] * b + P[1] * e      # 파라미터 2개: 기준의 온도 s 와 추가의 비중 a
        elif reader == 'mixc':
            P = [nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(NC))]; fwd = lambda b, e: P[0] * b + P[1] * e     # 기준의 온도 1개 + 클래스별 비중 19개
        elif reader == 'one': P = [nn.Parameter(torch.zeros(1))]; fwd = lambda b, e: b + P[0] * e      # 파라미터 1개: 모든 클래스가 같은 비중
        elif reader == 'cls': P = [nn.Parameter(torch.zeros(NC))]; fwd = lambda b, e: b + P[0] * e
        elif reader == 'gate':
            # 기준이 확신 없을 때만 추가 증거를 쓴다: out = B + w(m) * a_c * z(E)_c, m = 기준 softmax 의 1등-2등 차, w = sigmoid(k*(m0-m)). 파라미터 19+2.
            P = [nn.Parameter(torch.zeros(NC)), nn.Parameter(torch.tensor(2.0)), nn.Parameter(torch.tensor(0.5))]
            def fwd(b, e, P=P):
                t = b.softmax(1).topk(2, 1).values; m = t[:, :1] - t[:, 1:2]
                return b + torch.sigmoid(F.softplus(P[1]) * 4 * (P[2] - m)) * (P[0] * e)
        elif reader == 'gate2':
            # 기준이 확신 없고 추가 모델이 확신 있을 때만 따른다: w = sig(kB*(tB - mB)) * sig(kE*(mE - tE)), m = softmax 1등-2등 차. 파라미터 1 + 4.
            P = [nn.Parameter(torch.zeros(1)), nn.Parameter(torch.tensor(2.0)), nn.Parameter(torch.tensor(0.5)), nn.Parameter(torch.tensor(2.0)), nn.Parameter(torch.tensor(0.5))]
            def fwd(b, e, P=P):
                tb = b.softmax(1).topk(2, 1).values; mb_ = tb[:, :1] - tb[:, 1:2]; te_ = e.softmax(1).topk(2, 1).values; me_ = te_[:, :1] - te_[:, 1:2]
                return b + torch.sigmoid(F.softplus(P[1]) * 4 * (P[2] - mb_)) * torch.sigmoid(F.softplus(P[3]) * 4 * (me_ - P[4])) * (P[0] * e)
        elif reader == 'linw':
            P = [nn.Parameter(torch.zeros(NC, NC))]; fwd = lambda b, e: b + e @ P[0].T        # 편향 없는 선형
        elif reader == 'lin':
            P = [nn.Parameter(torch.zeros(NC, NC)), nn.Parameter(torch.zeros(NC))]; fwd = lambda b, e: b + e @ P[0].T + P[1]
        elif reader in ('mlpres', 'mlp'):
            din = NC + (0 if E is None else NC); net = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, NC))
            if reader == 'mlpres': nn.init.zeros_(net[2].weight); nn.init.zeros_(net[2].bias)
            P = list(net.parameters())
            def fwd(b, e, net=net, res=(reader == 'mlpres')):
                x = (b - mb) / sb if e is None else torch.cat([(b - mb) / sb, e], 1); o = net(x); return b + o if res else o
        steps, lr, bs = (300, 0.05, 16384) if reader in ('one', 'cls', 'lin', 'gate', 'gate2', 'linw', 'mix', 'mixc') else (1500, 1e-3, 16384)
        op = torch.optim.AdamW(P, lr, weight_decay=args.wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps)
        for _ in range(steps):
            ix = torch.randint(len(tr), (bs,)); l = F.cross_entropy(fwd(Bt[ix], None if Et is None else Et[ix]), yt[ix]); op.zero_grad(); l.backward(); op.step(); sch.step()
        with torch.no_grad():
            Ee = None if E is None else (E[te] - mu) / sd
            pred[te] = torch.cat([fwd(B[te][i:i + 262144], None if Ee is None else Ee[i:i + 262144]).argmax(1) for i in range(0, len(te), 262144)])
    return pred
recs = sorted(set(rec)); rid = np.array([recs.index(r) for r in rec]); rpx = torch.from_numpy(rid[img])
def conf_rec(pred):   # 녹화별 혼동 행렬 (녹화 수, 19, 19)
    return np.bincount((rpx * NC * NC + y * NC + pred).numpy(), minlength=len(recs) * NC * NC).reshape(len(recs), NC, NC)
def miou_c(c): return float(np.nanmean(ious(c)))
def boot(pred, base_pred, nb=400, seed=0):
    # 녹화 단위로 다시 뽑아(짝지은 부트스트랩) 이득의 흔들림을 잰다: (표준편차, 5%, 95%)
    a, b = conf_rec(pred), conf_rec(base_pred); g = np.random.default_rng(seed); d = []
    for _ in range(nb):
        ix = g.integers(0, len(recs), len(recs)); d.append(miou_c(a[ix].sum(0)) - miou_c(b[ix].sum(0)))
    return [round(float(np.std(d)), 3), round(float(np.percentile(d, 5)), 3), round(float(np.percentile(d, 95)), 3)]
RAWP = B.argmax(1)
WGRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]; WPICK = []
R = {'n': n, 'px': int(len(y)), 'raw': summarize(B.argmax(1)), 'runs': {}}; print('raw', {k: round(v, 2) for k, v in R['raw'].items() if k != 'per_class'}, flush=True)
FOLD = {'image': folds_image(), 'rec': folds_rec()}; t0 = time.time()
for fk in args.folds.split(','):
    for reader in args.readers.split(','):
        variants = [('base', None)] if reader in ('mlpres', 'mlp') else []
        for nm in names:
            variants += [(f'{nm}', ('same', nm))] + [(f'{nm}@{k}', (k, nm)) for k in args.nulls.split(',')]
        for vn, spec in variants:
            E = None if spec is None else extra_px(spec[1], spec[0]); ps = [fit_predict(reader, E, FOLD[fk], s) for s in range(args.seeds)]; rs = [summarize(q) for q in ps]
            m = {k: float(np.mean([r[k] for r in rs])) for k in ('all', 'day', 'night')}; m['std'] = float(np.std([r['all'] for r in rs])); m['per_class'] = np.mean([r['per_class'] for r in rs], 0).tolist()
            m['boot_sd_p5_p95'] = boot(ps[0], RAWP)
            if reader == 'wsel': m['w_picked'] = WPICK[:args.k]; WPICK.clear()
            R['runs'][f'{fk}/{reader}/{vn}'] = m
            print(f"{fk:5s} {reader:6s} {vn:34s} {m['all']:6.2f} (Δ{m['all'] - R['raw']['all']:+.2f}) 낮 Δ{m['day'] - R['raw']['day']:+.2f} 밤 Δ{m['night'] - R['raw']['night']:+.2f} ±{m['std']:.2f} 부트 sd {m['boot_sd_p5_p95'][0]:.2f} [{m['boot_sd_p5_p95'][1]:+.2f},{m['boot_sd_p5_p95'][2]:+.2f}]  {time.time() - t0:.0f}s", flush=True)
            json.dump(R, open(args.out, 'w'), indent=1)
print('CALIB_DONE', flush=True)
