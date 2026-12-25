# 따로 학습한 전용 인코더(단독 모델)의 특징과 예측을 그림으로 만든다(CPU).
#   python mk_sa_panels.py <picks.json> <출력 폴더> <이름=last.pth> [<이름=last.pth> ...]
#   팔 A: 256채널 1/16 격자 특징, 팔 B · C: 머리가 읽는 128채널 1/4 격자 특징. 예측은 1/4 격자 argmax.
import sys, json, numpy as np, torch, torch.nn.functional as F
sys.path[:0] = ['.', 'semseg/models/sam2']
from PIL import Image
import tools.stack_complement as S
from semseg.models.reliadino.sparse_standalone import StandaloneSparseSeg
torch.set_num_threads(2); torch.manual_seed(0)
picks = json.load(open(sys.argv[1])); OUT = sys.argv[2].rstrip('/') + '/'; specs = [a.split('=', 1) for a in sys.argv[3:]]
side, p0, p1 = 1024, 224, 800          # 1080x1920 을 1024 정사각에 넣으면 영상 줄은 224 ~ 800
PAL = np.array([[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],[153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],[220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32]], np.uint8)

def pca_rgb(Fm, r0, r1):
    """mk_feat_panels.py 와 같은 그리기: 유효 줄의 주성분 3개를 첫 성분의 표준편차 하나로 나눠 색으로."""
    X = Fm[:, r0:r1].flatten(1).T.float(); Xc = X - X.mean(0); U, Sv, Vh = torch.linalg.svd(Xc, full_matrices=False)
    ev = (Sv ** 2) / (Sv ** 2).sum(); p = ev[ev > 0]; eff = float(torch.exp(-(p * p.log()).sum())); proj = Xc @ Vh[:3].T; sd = proj[:, 0].std().clamp_min(1e-8)
    img = (proj / (2.5 * sd)).clamp(-1, 1) * 0.5 + 0.5; h, w = r1 - r0, Fm.shape[2]
    return (img.reshape(h, w, 3).numpy() * 255).astype(np.uint8), dict(ev=[round(float(v) * 100, 1) for v in ev[:3]], eff_rank=round(eff, 1), dim=int(Fm.shape[0]), grid=f'{w}x{h}')

def save(a, name, size=(512, 288), mode=Image.NEAREST): Image.fromarray(a).resize(size, mode).save(OUT + name)

meta = {}
with torch.no_grad():
    for name, path in specs:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        model = StandaloneSparseSeg(ck['arm'], num_classes=ck.get('num_classes', 19)); model.load_state_dict(ck['state_dict']); model.eval()
        ds = S._make_dataset(ck['dataset_cfg'], '/mnt/SSD2/dset/MUSES', side, 'val')
        for tag, i in picks:
            smp = ds[i]; x = smp[0][0][None].float(); g = torch.as_tensor(np.asarray(smp[1])).long()
            out = model(x); Fm = out['feat'][0]; k = side // Fm.shape[-1]          # 격자 한 칸의 화소 수(16 또는 4)
            im, st = pca_rgb(Fm, p0 // k, p1 // k); save(im, f'sa_{tag}_{name}_feat.png')
            L = out['logits'][0].float(); Lq = L.argmax(0)[p0 // 4:p1 // 4]; gq = g[2::4, 2::4][p0 // 4:p1 // 4]
            pim = PAL[Lq.numpy()]; pim[gq.numpy() == 255] = 0; save(pim, f'sa_{tag}_{name}_pred.png')
            ok = gq != 255; st['pred_px_acc'] = round(100 * float((Lq[ok] == gq[ok]).float().mean()), 1); st['arm'] = ck['arm']
            st['n_pred_classes'] = int(len(torch.unique(Lq[ok])))
            meta.setdefault(tag, {})[name] = st; print(tag, name, json.dumps(st, ensure_ascii=False), flush=True)
json.dump(meta, open(OUT + 'sa_meta.json', 'w'), ensure_ascii=False, indent=1); print('SA_DONE', flush=True)
