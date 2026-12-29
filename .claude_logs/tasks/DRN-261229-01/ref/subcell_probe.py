"""[후보 선정용 사전 확인] 융합 결과 토큰에 희소 센서의 얕은 블록 토큰이 가진 "칸 안(4x4) 위치 정보"가 빠져 있는가.

실제 가중치 · 실제 데이터(MUSES), 추론 + 선형 분류기. 패치 토큰 하나에서 그 칸의 4x4 하위 칸 라벨 16개를 맞힌다.
기준 표현: (a) 융합 직후 토큰  (b) 모델의 최종 로짓(stride 4).  더하는 것: 희소 센서의 블록 6 · 12 · 24 토큰.
대조: 같은 조건 칸(날씨/시간)의 다른 영상 토큰을 붙임(차원만 늘린 효과). 이득 = 붙임 - 기준, 순이득 = 붙임 - 대조.
사용: python subcell_probe.py <cfg> <ckpt> <root> <out.json> [n_train] [n_val] [side]
"""
import json, random, sys, time
from pathlib import Path
sys.path[:0] = ['.', 'semseg/models/sam2']
import numpy as np, torch, yaml, torch.nn as nn, torch.nn.functional as F
import val as V
cfgp, ck, root, out = sys.argv[1:5]
ntr = int(sys.argv[5]) if len(sys.argv) > 5 else 160
nva = int(sys.argv[6]) if len(sys.argv) > 6 else 120
side = int(sys.argv[7]) if len(sys.argv) > 7 else 1024
t0 = time.time(); dev = torch.device('cuda'); torch.manual_seed(0); random.seed(0)
cfg = yaml.safe_load(open(cfgp)); cfg['MODEL']['RESUME_ENABLE'] = False; cfg['MODEL']['AUTO_RESUME'] = False
D = cfg['DATASET']; D['ROOT'] = root
if isinstance(D.get('PHYSAUG'), dict): D['PHYSAUG']['ENABLE'] = False
V.setup_cudnn(); net = V.load_model(cfg, Path(ck), dev).eval(); enc = net.encoder
MO = list(D['MODALS']); h = side // 16; NC = 19; SP = [i for i, m in enumerate(MO) if m != 'img']
buf = {}; st = {'i': 0}; fo = enc.forward
def fwd(x, i, *a, **k):
    st['i'] = int(i); return fo(x, i, *a, **k)
enc.forward = fwd
def hk(b):
    def f(_m, _i, o):
        o = o[0] if isinstance(o, tuple) else o; buf[(st['i'], b)] = o[0][-h * h:].float()
    return f
for b in (6, 12, 24): enc.backbone.blocks[b - 1].register_forward_hook(hk(b))
tf = V.get_val_augmentation([side, side], dataset_cfg=D)
S = {}
for sp, n in (('train', ntr), ('val', nva)):
    ds, _ = V.create_dataset(D, sp, tf, sp, macvi=False, eval_day=False)
    idx = sorted(random.sample(range(len(ds)), min(n, len(ds)))); acc = {}; cond = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for q, i in enumerate(idx):
            it = ds[i]; x = [t[None].float().to(dev) for t in it[0]]; g = torch.as_tensor(np.asarray(it[1])).long().to(dev)
            r = net(x, multimask_output=True); lg = r[0].float()
            lg = F.interpolate(lg, size=(4 * h, 4 * h), mode='bilinear', align_corners=False)
            oh = F.one_hot(torch.where(g == 255, NC, g), NC + 1).permute(2, 0, 1)[None].float()
            oh = F.adaptive_avg_pool2d(oh, 4 * h)[0]; lab = oh[:NC].argmax(0); lab[oh[NC] > 0.5] = 255
            Y = F.pixel_unshuffle(lab[None, None].float(), 4)[0].flatten(1).T.long()           # (N,16)
            L = lg[0].reshape(NC, h, 4, h, 4).permute(1, 3, 2, 4, 0).reshape(h * h, 16, NC)     # (N,16,19)
            L2 = F.pixel_unshuffle(lab[None, None].float(), 4)                                  # 순서 확인용
            ok = (Y != 255).any(1)
            d = {'Y': Y[ok].to(torch.uint8), 'logit': L[ok].half(), 'fuse': net._last_fused_postfusion[0].flatten(1).T[ok].half()}
            for m in SP:
                for b in (6, 12, 24): d[f'{MO[m]}/b{b}'] = buf[(m, b)][ok].half()
            for k, v in d.items(): acc.setdefault(k, []).append(v.cpu())
            p = str(ds.files[i])
            w = next((c for c in ('clear', 'fog', 'rain', 'snow') if f'/{c}/' in p), 'x'); td = 'night' if '/night/' in p else 'day'; cond.append((w, td))
            if q % 40 == 0: print(f'[{sp}] {q + 1}/{len(idx)} {time.time() - t0:.0f}s', flush=True)
    S[sp] = (acc, cond)
print('conditions', {str(c): S['val'][1].count(c) for c in set(S['val'][1])}, flush=True)
def shuffled(lst, cond, ref):
    """같은 조건의 다른 영상 토큰. 길이는 ref 영상에 맞춰 순환."""
    o = []
    for i, r in enumerate(ref):
        c = [j for j in range(len(lst)) if j != i and cond[j] == cond[i]] or [j for j in range(len(lst)) if j != i]
        t = lst[random.choice(c)]; o.append(t[torch.arange(r.shape[0]) % t.shape[0]])
    return o
def cat(sp, keys, null=()):
    a, c = S[sp]; parts = []
    for k in keys: parts.append(torch.cat(shuffled(a[k], c, a['Y']) if k in null else a[k]))
    return torch.cat(parts, 1) if parts else None
def iou(P, Y):
    P, Y = P.flatten(), Y.flatten(); m = Y != 255
    H = torch.bincount(Y[m] * NC + P[m], minlength=NC * NC).reshape(NC, NC).double(); d = H.diag()
    return (100 * d / (H.sum(0) + H.sum(1) - d).clamp_min(1)).cpu().numpy()
SMALL = [3, 4, 5, 6, 7, 11, 12, 17, 18]
Ytr, Yva = (torch.cat(S[s][0]['Y']).to(dev).long() for s in ('train', 'val'))
Ltr, Lva = (torch.cat(S[s][0]['logit']).to(dev) for s in ('train', 'val'))
R = {'cfg': cfgp, 'ckpt': ck, 'n': [ntr, nva], 'side': side, 'model_logit': None, 'probe': {}}
b0 = iou(Lva.float().argmax(-1), Yva); R['model_logit'] = [round(b0.mean(), 2), round(b0[SMALL].mean(), 2)]; print('model logit', R['model_logit'], flush=True)
def probe(name, keys, null=(), use_logit=False, seeds=2, steps=1500):
    Xt, Xv = cat('train', keys, null), cat('val', keys, null); Xt, Xv = Xt.to(dev), Xv.to(dev)
    mu = Xt.float().mean(0); sd = Xt.float().std(0).clamp_min(1e-4); rs = []
    for s in range(seeds):
        torch.manual_seed(s); W = nn.Linear(Xt.shape[1], 16 * NC).to(dev); nn.init.zeros_(W.weight); nn.init.zeros_(W.bias)
        opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            j = torch.randint(0, Xt.shape[0], (4096,), device=dev); o = W((Xt[j].float() - mu) / sd).view(-1, 16, NC)
            if use_logit: o = o + Ltr[j].float()
            loss = F.cross_entropy(o.flatten(0, 1), Ytr[j].flatten(), ignore_index=255); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            P = torch.cat([(W((Xv[a:a + 16384].float() - mu) / sd).view(-1, 16, NC) + (Lva[a:a + 16384].float() if use_logit else 0)).argmax(-1) for a in range(0, Xv.shape[0], 16384)])
        r = iou(P, Yva); rs.append([r.mean(), r[SMALL].mean()])
    rs = np.array(rs); R['probe'][name] = {'mIoU': [round(v, 2) for v in rs[:, 0]], 'small9': [round(v, 2) for v in rs[:, 1]]}
    print(f'{name:38s} mIoU {rs[:, 0].mean():6.2f}  small9 {rs[:, 1].mean():6.2f}   {time.time() - t0:.0f}s', flush=True); json.dump(R, open(out, 'w'), indent=1)
probe('fuse', ['fuse'])
for k in ('lidar/b6', 'lidar/b12', 'lidar/b24'): probe(f'fuse+{k}', ['fuse', k])
probe('fuse+lidar/b6@null', ['fuse', 'lidar/b6'], null=('lidar/b6',))
for k in ('event/b6', 'radar/b6'): probe(f'fuse+{k}', ['fuse', k])
probe('logit+lidar/b6', ['lidar/b6'], use_logit=True)
probe('logit+lidar/b6@null', ['lidar/b6'], null=('lidar/b6',), use_logit=True)
print('PROBE_DONE', f'{time.time() - t0:.0f}s')
