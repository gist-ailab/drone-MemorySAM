# LiDAR 단독 모델(DRN-261222-02 L2)에서 특징을 뽑아 그림으로 만든다(CPU).
#   LiDAR 입력 지도 · 함께 학습한 전용 인코더의 출력 · 무작위 초기화 인코더의 출력 · 동결 ViT 블록 6 토큰 · 블록 24 토큰 · LiDAR 단독 예측 · 정답 · RGB
import sys, json, yaml, numpy as np, torch, torch.nn.functional as F
sys.path[:0] = ['.', 'semseg/models/sam2']
from pathlib import Path
from PIL import Image
from torch.nn.attention import sdpa_kernel, SDPBackend
import val as V
from semseg.datasets.muses import MUSES
from semseg.augmentations_mm import get_val_augmentation
from semseg.models.reliadino.sparse_inject import _SparseEncoder
torch.set_num_threads(4); torch.manual_seed(0)
OUT = '/home/jemo/.claude/jobs/f00bac8d/tmp/art/img/'; side = 1024
picks = json.load(open(sys.argv[1]))      # [[tag, index], ...]
cfg = yaml.safe_load(open('configs/hinton-muses_l_P39_1_physaugoff_taps_screen40_A2L9singlepassSRinj_s2_768.yaml')); cfg['MODEL']['RESUME_ENABLE'] = False; Dc = cfg['DATASET']
PAL = np.array([[128,64,128],[244,35,232],[70,70,70],[102,102,156],[190,153,153],[153,153,153],[250,170,30],[220,220,0],[107,142,35],[152,251,152],[70,130,180],[220,20,60],[255,0,0],[0,0,142],[0,0,70],[0,60,100],[0,80,100],[0,0,230],[119,11,32]], np.uint8)
def pca_rgb(Fm, r0, r1):
    """(C,h,w) 특징의 유효 줄만 써서 주성분 3개를 색으로. 세 성분을 '첫 성분의 표준편차' 하나로 같이 나눈다 → 한 방향으로 붕괴한 특징은 한 가지 색조로만 변한다."""
    X = Fm[:, r0:r1].flatten(1).T.float(); Xc = X - X.mean(0); U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    ev = (S ** 2) / (S ** 2).sum(); p = ev[ev > 0]; eff = float(torch.exp(-(p * p.log()).sum())); proj = Xc @ Vh[:3].T; sd = proj[:, 0].std().clamp_min(1e-8)
    img = (proj / (2.5 * sd)).clamp(-1, 1) * 0.5 + 0.5; h, w = r1 - r0, Fm.shape[2]
    cos = float(F.cosine_similarity(X, X.mean(0, keepdim=True)).mean())
    return (img.reshape(h, w, 3).numpy() * 255).astype(np.uint8), dict(ev=[round(float(v) * 100, 1) for v in ev[:3]], eff_rank=round(eff, 1), cos_to_mean=round(cos, 3), dim=int(Fm.shape[0]))
def save(a, name, size=(512, 288), mode=Image.NEAREST): Image.fromarray(a).resize(size, mode).save(OUT + name)
with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
    net = V.load_model(cfg, Path('/home/jemo/.claude/jobs/f00bac8d/tmp/plumb/l2.pth'), torch.device('cpu')).eval(); enc = net.encoder; inj = enc.sparse_inject
    ds = MUSES('/mnt/SSD2/dset/MUSES', 'val', get_val_augmentation([side, side], dataset_cfg=Dc), Dc['MODALS'])
    store = {}; orig = inj.encode
    def encode(x, mi, hw): T = orig(x, mi, hw); store['T'] = T; return T
    inj.encode = encode; B = {}
    for j in (6, 24): enc.backbone.blocks[j - 1].register_forward_hook(lambda m, i, o, j=j: B.__setitem__(j, (o[0] if isinstance(o, tuple) else o)[0]))
    rnd = _SparseEncoder(32, 256).eval(); meta = {}
    for tag, i in picks:
        s = ds[i]; x = [t[None].float() for t in s[0]]; g = torch.as_tensor(np.asarray(s[1])).long()
        rows = (g != 255).any(1).nonzero().squeeze(1); p0, p1 = 224, 800; r0, r1 = p0 // 16, p1 // 16; n_tok = (side // 16) ** 2
        enc._sparse_skip = True; L = net(x, multimask_output=True)[0][0].float(); b6, b24 = B[6][-n_tok:].T.reshape(-1, 64, 64), B[24][-n_tok:].T.reshape(-1, 64, 64)
        enc._sparse_skip = False; net(x, multimask_output=True); T = store['T'][0]; Tr = rnd(x[0], (64, 64))[0]
        m = {}
        for nm, Fm in (('encjoint', T), ('encrand', Tr), ('b6', b6), ('b24', b24)):
            im, st = pca_rgb(Fm, r0, r1); save(im, f'feat_{tag}_{nm}.png'); m[nm] = st
        lid = F.max_pool2d(x[0][:, :, p0:p1], 4)[0].permute(1, 2, 0).clamp(0, 1).numpy(); save((lid * 255).astype(np.uint8), f'feat_{tag}_lidar.png')
        valid = float((x[0][0, :, p0:p1].abs().amax(0) > 1e-6).float().mean()); m['lidar_valid_pct'] = round(100 * valid, 1)
        Lq = F.interpolate(L[None], size=(256, 256), mode='bilinear', align_corners=False)[0].argmax(0)[p0 // 4:p1 // 4]; gq = g[2::4, 2::4][p0 // 4:p1 // 4]
        pim = PAL[Lq.numpy()]; pim[gq.numpy() == 255] = 0; save(pim, f'feat_{tag}_pred.png')
        gim = np.zeros((*gq.shape, 3), np.uint8); ok = gq.numpy() != 255; gim[ok] = PAL[gq.numpy()[ok]]; save(gim, f'feat_{tag}_gt.png')
        okm = gq != 255; m['pred_px_acc'] = round(100 * float((Lq[okm] == gq[okm]).float().mean()), 1)
        Image.open(ds.files[i]).convert('RGB').resize((512, 288), Image.BICUBIC).save(OUT + f'feat_{tag}_rgb.jpg', quality=82)
        m['cell'] = ds.files[i].split('/val/')[1].rsplit('/', 1)[0]; meta[tag] = m; print(tag, json.dumps(m, ensure_ascii=False), flush=True)
json.dump(meta, open(OUT + '../feat_meta.json', 'w'), ensure_ascii=False, indent=1); print('FEAT_DONE', flush=True)
