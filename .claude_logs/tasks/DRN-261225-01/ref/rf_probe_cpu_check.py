# [DRN-261225-01] 2026-12-25 CPU 확인 스크립트. 결과(plan.md 2-1절)는 이 파일의 이전 판(원본 화소 768차원 'raw' 포함, 스레드 4, 분류기 1000 step · 배치 4096)으로 냈다.
# 이 사본은 그 뒤 메모리를 줄이려고 'raw' 계열을 뺀 판이다(다시 돌리지는 않았다).
# CPU 확인: LiDAR 지도에서 토큰(16x16) 하나의 클래스를 맞히는 데 "주변을 얼마나 넓게 보는가"와 "위치"가 얼마나 기여하는가.
# enc_diag2.py 와 같은 토큰 라벨(다수 클래스, 무시 화소 절반 이상이면 제외)과 같은 2층 분류기(512, 2000 step).
import sys, json, yaml, random, time, numpy as np, torch, torch.nn.functional as F
sys.path[:0] = ['.', 'semseg/models/sam2']
from semseg.datasets.muses import MUSES
from semseg.augmentations_mm import get_val_augmentation
cfgp, root, out, ntr, nva, side = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
torch.set_num_threads(2); torch.manual_seed(0); random.seed(0); np.random.seed(0)
cfg = yaml.safe_load(open(cfgp)); D = cfg['DATASET']; D.get('PHYSAUG', {}) and D['PHYSAUG'].update(ENABLE=False)
NC = 19; h = side // 16
def ctx(x, k):
    """유효 화소 정규화 평균(3채널) + 유효 비율 + 최댓값(3채널): 창 = k 토큰(= 16k 화소), 출력 격자 = 토큰 격자."""
    valid = (x.abs().amax(1, keepdim=True) > 1e-6).float()
    num = F.avg_pool2d(x * valid, 16); den = F.avg_pool2d(valid, 16); mx = F.max_pool2d(x * valid, 16)
    if k > 1:
        p = k // 2
        num = F.avg_pool2d(num, k, 1, p, count_include_pad=False); den2 = F.avg_pool2d(den, k, 1, p, count_include_pad=False)
        mx = F.max_pool2d(mx, k, 1, p); mean = num / den2.clamp_min(1e-6); den = den2
    else:
        mean = num / den.clamp_min(1e-6)
    return torch.cat([mean, den, mx], 1)[0].flatten(1).T          # (h*h, 7)
def collect(split, n):
    ds = MUSES(D['ROOT'] if root == '-' else root, split, get_val_augmentation([side, side], dataset_cfg=D), D['MODALS'])
    Z = {}; Y = []; N = []
    for i in random.sample(range(len(ds)), n):
        s = ds[i]; x = s[0][0][None].float(); g = torch.as_tensor(np.asarray(s[1])).long()
        H = torch.stack([F.avg_pool2d((g == (255 if c == NC else c))[None, None].float(), 16)[0, 0] for c in range(NC + 1)], -1).reshape(-1, NC + 1)
        y = H[:, :NC].argmax(1); ok = H[:, NC] < .5
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, h), indexing='ij'); pos = torch.stack([yy, xx], -1).reshape(-1, 2)
        q = {'pos': pos}
        c = [ctx(x, k) for k in (1, 3, 9, 27)]
        q['ctx1'] = c[0]; q['ctx3'] = torch.cat(c[:2], 1); q['ctx9'] = torch.cat(c[:3], 1); q['ctx27'] = torch.cat(c, 1)
        q['ctx1+pos'] = torch.cat([c[0], pos], 1); q['ctx27+pos'] = torch.cat(c + [pos], 1)
        for a, t in q.items(): Z.setdefault(a, []).append(t[ok].float())
        Y.append(y[ok]); N.append('night' in ds.files[i].split('/')[-2] or '/night/' in ds.files[i])
    return {a: torch.cat(t) for a, t in Z.items()}, torch.cat(Y)
def miou(yv, p):
    c = np.bincount((yv * NC + p).numpy(), minlength=NC * NC).reshape(NC, NC)
    return 100 * float(np.nanmean([c[i, i] / max(1, c[i].sum() + c[:, i].sum() - c[i, i]) for i in range(NC)]))
t0 = time.time(); Xt, yt = collect('train', ntr); Xv, yv = collect('val', nva); print('collect', round(time.time() - t0), 's tokens', len(yt), len(yv), flush=True)
R = {'side': side, 'tokens': [len(yt), len(yv)], 'probe': {}}
for a in Xt:
    res = []
    for seed in range(2):
        torch.manual_seed(seed); X, Xe = Xt[a], Xv[a]; mu, sd = X.mean(0), X.std(0).clamp_min(1e-4)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, NC)); S = 1000
        op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, S)
        for _ in range(S):
            ix = torch.randint(len(X), (4096,)); l = F.cross_entropy(net((X[ix] - mu) / sd), yt[ix]); op.zero_grad(); l.backward(); op.step(); sch.step()
        with torch.no_grad(): p = torch.cat([net((c - mu) / sd).argmax(1) for c in Xe.split(65536)])
        res.append(miou(yv, p))
    R['probe'][a] = [round(float(np.mean(res)), 2), round(float(np.std(res)), 2), X.shape[1]]; print(a, R['probe'][a], round(time.time() - t0), 's', flush=True); json.dump(R, open(out, 'w'), indent=1)
print('DONE', flush=True)
