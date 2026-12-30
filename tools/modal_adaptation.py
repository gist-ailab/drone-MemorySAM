#!/usr/bin/env python3
"""
tools/modal_adaptation.py — [분석항목 1] VFM 인코더에서 non-RGB 모달리티가 adapter로
얼마나 적응했는가 — model-agnostic, P31/32/33/34+ 재사용.

Measures, PER MODALITY, how much the injected adapters (SoftMoE-LoRA / plain LoRA)
actually change the frozen VFM encoder's behavior, by running the SAME forward twice —
adapters ACTIVE vs adapters ZEROED (forward hook `output*0` on every adapter module,
valid because every adapter site is ADDITIVE: qkv += moe(x) / qkv += B(A(x))) —
and diffing the per-modal signals the model already exposes:

  A. encoder-feature shift : ||f_on − f_off|| / ||f_off||, cos(f_on, f_off)
                             (from `_last_per_modal_feats`, fpn[0] 32ch stride-4)
  B. output shift          : same on per-modal seg logits (`_last_per_modal_outputs`)
  C. per-modal accuracy Δ  : pixel-acc(on) − pixel-acc(off) of each modality's
                             STANDALONE prediction vs GT — "adapter가 이 모달의 인식을
                             실제로 개선했는가" (적응의 최종 지표)
  D. standalone mIoU       : per-modal 단독 예측의 mIoU(on/off) + 융합 최종 예측의
                             acc·mIoU — WR(256) 격자, GT 에 없는 클래스는 평균에서 제외.
                             `--zero-modals rgb,event` 처럼 고른 센서 입력을 0 으로 채운
                             상태에서 재면 "그 센서 흐름만으로 얼마나 맞는가"를 잰다
                             (0 채움은 missing_modality_eval.zero_fill 재사용 = 결측
                             평가와 같은 입력 공간).

Interpretation: RGB는 VFM 사전학습 도메인이라 shift가 작아도 정상. non-RGB(depth/
event/lidar)의 shift/Δacc가 RGB보다 작으면 = adapter가 그 모달에 적응하지 못한 것
(dead adaptation). 정적 보완 지표(per-site ||dW||, per-expert 사용률)는
tools/adapter_health.py (state_dict-only)가 담당 — 함께 읽을 것.

Usage:
  python tools/modal_adaptation.py --cfg <model.yaml> --model_path <ckpt> \
    --dataset-root <DELIVER> --conditions night,sun --max-imgs 40 --gpu 0 --out <prefix> \
    [--zero-modals rgb,event] [--no-off]

Output: <out>.json + <out>.md  (per-condition × per-modality table + fused 행)
"""
import argparse, os, sys, json
from pathlib import Path
import numpy as np
import os as _os, sys as _sys
if '--gpu' in _sys.argv[:-1]:  # torch 를 불러오기 전에 정해야 먹는다. 이미 지정된 GPU 는 덮어쓰지 않는다
    _os.environ.setdefault('CUDA_VISIBLE_DEVICES', _sys.argv[_sys.argv.index('--gpu') + 1])
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import val as V
from tools.missing_modality_eval import zero_fill  # 결측 평가와 같은 0-채움 입력 공간

WR = 256


def rs_nn(t, hw):
    return F.interpolate(t[None, None].float(), size=(hw, hw), mode='nearest')[0, 0].long()


def _fmt(x, spec=''):
    """리포트 문자열화 — None(계산 안 함)은 '-', 나머지는 기존 서식 그대로."""
    return '-' if x is None else format(x, spec)


def miou_pct(cf):
    """혼동행렬 → mIoU % (소수 둘째 자리). per-class IoU 식은 module_ablation.miou_of
    와 동일하되, GT(행)에 한 번도 나오지 않은 클래스는 평균에서 뺀다. 셀 수 있는
    클래스가 없으면 None."""
    ious = [cf[c, c] / max(1, cf[c, :].sum() + cf[:, c].sum() - cf[c, c])
            for c in range(cf.shape[0]) if cf[c, :].sum() > 0]
    return round(float(np.mean(ious)) * 100, 2) if ious else None


def find_adapter_modules(core):
    """Every additive adapter module on the encoder path, family-agnostic.
    Returns (modules, kind, mechanism). SAM2 SoftMoE family exposes moe_layers_q/v;
    plain-LoRA families inject linear_b_* (output added → hook o*0); ReliaDINO(P34)의
    MultiModalLoRAQKV는 delta가 내부에서 합쳐지므로 `scale=0` 토글로 끈다."""
    mods = []
    if hasattr(core, 'moe_layers_q'):
        mods = list(core.moe_layers_q) + list(getattr(core, 'moe_layers_v', []))
        if mods:
            return mods, 'softmoe_lora', 'hook'
    for name, m in core.named_modules():
        if name.rsplit('.', 1)[-1] in ('linear_b_q', 'linear_b_v', 'linear_b'):
            mods.append(m)
    if mods:
        return mods, 'plain_lora', 'hook'
    for name, m in core.named_modules():
        if type(m).__name__ == 'MultiModalLoRAQKV' and hasattr(m, 'scale'):
            mods.append(m)
    if mods:
        return mods, 'mm_lora', 'scale'
    return mods, 'none', 'none'


class AdapterSwitch:
    """Context manager: disable every adapter — additive 모듈은 output hook `o*0`,
    scale-carrying wrapper(MultiModalLoRAQKV)는 scale=0."""
    def __init__(self, modules, mechanism='hook'):
        self.modules = modules
        self.mechanism = mechanism
        self.handles = []
        self.saved = []

    def __enter__(self):
        if self.mechanism == 'scale':
            self.saved = [m.scale for m in self.modules]
            for m in self.modules:
                m.scale = 0.0
        else:
            self.handles = [m.register_forward_hook(lambda mod, i, o: o * 0)
                            for m in self.modules]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []
        if self.mechanism == 'scale':
            for m, s in zip(self.modules, self.saved):
                m.scale = s
            self.saved = []


def flat_stats(f_on, f_off):
    """Relative shift + cosine between two feature tensors (any shape)."""
    a, b = f_on.flatten().float(), f_off.flatten().float()
    rel = (a - b).norm().item() / max(b.norm().item(), 1e-8)
    cos = F.cosine_similarity(a[None], b[None]).item()
    return rel, cos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--dataset-root', default=None)
    ap.add_argument('--conditions', default='night,sun')
    ap.add_argument('--split', default='test', choices=['val', 'test'])
    ap.add_argument('--max-imgs', type=int, default=40)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--zero-modals', default='',
                    help='쉼표로 구분한 센서 이름 — 이 센서들의 입력을 0 으로 채워 forward '
                         '(adapter on/off 두 forward 모두 같은 0-채움 입력). 이름은 '
                         'DATASET.MODALS 에 있어야 한다.')
    ap.add_argument('--no-off', action='store_true',
                    help='adapter 를 끈 둘째 forward 건너뛰기(시간 절반). off 관련 필드는 '
                         'JSON null / md "-" — 단독 예측 재기만으로 충분할 때.')
    args = ap.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', args.gpu)  # 이미 지정된 GPU 는 덮어쓰지 않는다
    os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')

    import yaml
    with open(args.cfg) as f:
        cfg = yaml.safe_load(f)
    cfg['MODEL']['RESUME_ENABLE'] = False
    ds_cfg = cfg['DATASET']
    if args.dataset_root:
        ds_cfg['ROOT'] = args.dataset_root
    if isinstance(ds_cfg.get('PHYSAUG'), dict):
        ds_cfg['PHYSAUG']['ENABLE'] = False
    modals = ds_cfg.get('MODALS', [])
    zero_names = [z.strip() for z in args.zero_modals.split(',') if z.strip()]
    bad = [z for z in zero_names if z not in modals]
    if bad:
        ap.error(f"--zero-modals 이름 {bad} 이(가) DATASET.MODALS {modals} 에 없다")
    zero_idx = [modals.index(z) for z in zero_names]
    device = torch.device(cfg['DEVICE'])
    V.setup_cudnn()
    isz = cfg.get('TEST', {}).get('IMAGE_SIZE', cfg['EVAL']['IMAGE_SIZE'])
    transform = V.get_val_augmentation(isz, dataset_cfg=ds_cfg)
    model = V.load_model(cfg, Path(args.model_path), device)
    model.eval()
    core = model.module if hasattr(model, 'module') else model

    adapters, kind, mechanism = find_adapter_modules(core)
    report = {'model': Path(args.model_path).stem, 'adapter_kind': kind,
              'n_adapter_modules': len(adapters), 'modals': modals,
              'zero_modals': zero_names, 'conditions': {}}
    if not adapters and not args.no_off:
        report['error'] = 'no additive adapter modules found — nothing to toggle'
        Path(args.out + '.json').write_text(json.dumps(report, indent=1))
        print('[modal_adaptation] SKIP: no adapters found'); return

    for cond in [c.strip() for c in args.conditions.split(',') if c.strip()]:
        ds_cfg['CASE'] = cond
        dataset, _ = V.create_dataset(ds_cfg, args.split, transform, args.split, macvi=False, eval_day=False)
        ign = getattr(dataset, 'ignore_label', 255)
        C = len(dataset.CLASSES)
        n = min(args.max_imgs, len(dataset))
        M = None
        acc = None  # per modality: [feat_rel, feat_cos, out_rel, out_cos, acc_on, acc_off, px]
        cf_on = cf_off = None  # per modality standalone-prediction confusion matrices
        cf_fused = np.zeros((C, C), np.int64)
        f_hits = f_px = 0.0
        pmo_any = False  # 한 번이라도 _last_per_modal_outputs 를 봤는가
        for idx in range(n):
            images, label, _ = dataset[idx]
            imgs = [im.unsqueeze(0).to(device) for im in images]
            if zero_idx:
                imgs = zero_fill(imgs, zero_idx)  # 원본 불변, on/off forward 가 같은 입력
            gt = rs_nn(torch.as_tensor(np.asarray(label)).to(device), WR).cpu().numpy()
            valid = gt != ign
            with torch.no_grad():
                out_on = model(imgs, multimask_output=True)
            f_on = [t.clone() for t in core._last_per_modal_feats]
            _pmo = getattr(core, '_last_per_modal_outputs', None)
            o_on = [t.clone() for t in _pmo] if _pmo is not None else None
            fused_pred = rs_nn(out_on[0][0].argmax(0), WR).cpu().numpy()
            np.add.at(cf_fused, (gt[valid], fused_pred[valid]), 1)
            f_hits += float(((fused_pred == gt) & valid).sum())
            f_px += float(valid.sum())
            f_off = o_off = None
            if not args.no_off:
                with AdapterSwitch(adapters, mechanism), torch.no_grad():
                    model(imgs, multimask_output=True)
                f_off = [t.clone() for t in core._last_per_modal_feats]
                _pmo = getattr(core, '_last_per_modal_outputs', None)
                o_off = [t.clone() for t in _pmo] if _pmo is not None else None
            if M is None:
                M = len(f_on)
                acc = np.zeros((M, 7))
                cf_on = [np.zeros((C, C), np.int64) for _ in range(M)]
                cf_off = [np.zeros((C, C), np.int64) for _ in range(M)]
            if o_on is not None:
                pmo_any = True
            has_out = o_on is not None and (args.no_off or o_off is not None)
            for i in range(M):
                if f_off is not None:
                    fr, fc = flat_stats(f_on[i], f_off[i])
                else:
                    fr = fc = 0.0
                if has_out:
                    p_on = rs_nn(o_on[i][0].argmax(0).to(device), WR).cpu().numpy()
                    np.add.at(cf_on[i], (gt[valid], p_on[valid]), 1)
                    h_on = float(((p_on == gt) & valid).sum())
                    if o_off is not None:
                        orr, oc = flat_stats(o_on[i], o_off[i])
                        p_off = rs_nn(o_off[i][0].argmax(0).to(device), WR).cpu().numpy()
                        np.add.at(cf_off[i], (gt[valid], p_off[valid]), 1)
                        h_off = float(((p_off == gt) & valid).sum())
                    else:
                        orr = oc = h_off = 0.0
                    acc[i] += [fr, fc, orr, oc, h_on, h_off, float(valid.sum())]
                else:
                    # per-modal 출력이 없는 family(예: ReliaDINO eval) — feat 지표만
                    acc[i] += [fr, fc, 0.0, 0.0, 0.0, 0.0, float(valid.sum())]
        res = {}
        for i in range(M):
            name = modals[i] if i < len(modals) else f'mod{i}'
            m_on = miou_pct(cf_on[i]) if pmo_any else None
            m_off = miou_pct(cf_off[i]) if (pmo_any and not args.no_off) else None
            if args.no_off:
                res[name] = {
                    'feat_shift_rel': None, 'feat_cos': None,
                    'out_shift_rel': None, 'out_cos': None,
                    'acc_adapter_on': round(acc[i, 4] / max(acc[i, 6], 1), 4),
                    'acc_adapter_off': None, 'acc_delta': None,
                    'miou_adapter_on': m_on, 'miou_adapter_off': None,
                }
            else:
                res[name] = {
                    'feat_shift_rel': round(acc[i, 0] / n, 4),
                    'feat_cos': round(acc[i, 1] / n, 4),
                    'out_shift_rel': round(acc[i, 2] / n, 4),
                    'out_cos': round(acc[i, 3] / n, 4),
                    'acc_adapter_on': round(acc[i, 4] / max(acc[i, 6], 1), 4),
                    'acc_adapter_off': round(acc[i, 5] / max(acc[i, 6], 1), 4),
                    'acc_delta': round((acc[i, 4] - acc[i, 5]) / max(acc[i, 6], 1), 4),
                    'miou_adapter_on': m_on,
                    'miou_adapter_off': m_off,
                }
        fused = {'acc': round(f_hits / max(f_px, 1.0), 4), 'miou': miou_pct(cf_fused)}
        report['conditions'][cond] = {'n': n, 'per_modality': res, 'fused': fused}
        print(f"[modal_adaptation] {cond}: " + '  '.join(
            f"{k}: Δfeat={_fmt(v['feat_shift_rel'], '.3f')} Δacc={_fmt(v['acc_delta'], '+.4f')}"
            f" mIoU(on)={_fmt(v['miou_adapter_on'], '.2f')}" for k, v in res.items())
            + f"  fused: mIoU={_fmt(fused['miou'], '.2f')}", flush=True)

    Path(args.out + '.json').write_text(json.dumps(report, indent=1))
    # markdown table
    lines = [f"# Modal adaptation report — `{report['model']}`",
             f"- adapter: **{kind}** ×{len(adapters)} modules (additive, zeroed via forward hook)",
             f"- zero modals: {', '.join(zero_names) if zero_names else '(none)'}",
             "- 읽는 법: non-RGB의 `feat_shift_rel`(적응 크기)·`acc_delta`(적응 효과)가 RGB 대비"
             " 현저히 작으면 그 모달은 adapter가 적응 못한 것 (dead adaptation).",
             ""]
    for cond, cd in report['conditions'].items():
        lines += [f"## {cond} (n={cd['n']})",
                  "| modality | feat_shift_rel | feat_cos | out_shift_rel | acc(on) | acc(off) | Δacc | mIoU(on) |",
                  "|---|---|---|---|---|---|---|---|"]
        for k, v in cd['per_modality'].items():
            lines.append(f"| {k} | {_fmt(v['feat_shift_rel'])} | {_fmt(v['feat_cos'])} | {_fmt(v['out_shift_rel'])} "
                         f"| {_fmt(v['acc_adapter_on'])} | {_fmt(v['acc_adapter_off'])} | {_fmt(v['acc_delta'], '+.4f')} "
                         f"| {_fmt(v['miou_adapter_on'])} |")
        fu = cd['fused']
        lines.append(f"| fused | - | - | - | {_fmt(fu['acc'])} | - | - | {_fmt(fu['miou'])} |")
        lines.append("")
    Path(args.out + '.md').write_text('\n'.join(lines))
    print(f"[modal_adaptation] wrote {args.out}.json / .md")


if __name__ == '__main__':
    main()
