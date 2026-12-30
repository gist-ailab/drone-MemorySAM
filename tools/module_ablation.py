#!/usr/bin/env python3
"""
tools/module_ablation.py — [분석항목 3] fusion/제안 모듈의 전후(A/B) 수치·피쳐 비교
— model-agnostic (존재하는 토글만 적용, graceful skip), P31/32/33/34+ 재사용.

Same checkpoint, same images — flips ONE named runtime switch at a time and reports,
vs the untouched baseline:

  - per-class IoU Δ + mIoU Δ  (WR-grid; 헤드라인 IoU는 eval_per_domain으로)
  - fused-feature change      : cos(m_feat_base, m_feat_toggled), rel-shift
  - fused-output change       : pixel-level pred agreement rate

TOGGLES (attr가 없으면 자동 skip — 어느 P 버전이든 안전):
  rbma_off        core.lambda_bias ← 0          (RBMA memory-attn bias 제거, P27+)
  router_off      core.learned_router_enable ← False   (P30+ learned router → 기본 융합)
  ctd_off         core.class_token_decoder_enable ← False (P30 CTD 출력 대체 제거)
  sdc_off         core.sdc_enable ← False       (P29+ SDC 조건 게이트 제거)
  temp_off        core.rbma_log_temp ← 0        (P31 보정 temperature 제거)
  cons_off        core.lambda_cons ← 0          (P31 consistency 2차 bias 제거)
  amf_uniform     core.amf_mode ← 'uniform'     (출력 융합 uniform으로)
  p44_validity_off  fusion.p44_validity_renorm ← False  (P44-V1 presence 재정규화 제거)
                  ⚠️ P44의 나머지(B-1 gradient·B-2 손실·B-3 마스킹·P45)는 학습 전용이라
                     eval 토글이 없다 — 그 효과는 학습된 가중치에 이미 들어 있다.

Usage:
  python tools/module_ablation.py --cfg <model.yaml> --model_path <ckpt> \
    --dataset-root <DELIVER> --conditions night --max-imgs 40 --gpu 0 \
    --toggles rbma_off,router_off,sdc_off --out <prefix>

Output: <out>.json + <out>.md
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


# name -> (getter, setter) pairs on `core`; setter returns restore-fn or None if N/A
def make_toggles(core, zero_idx=()):
    T = {}

    def attr_toggle(name, attr, value, is_param=False):
        if not hasattr(core, attr) or getattr(core, attr) is None:
            return
        def apply():
            old = getattr(core, attr)
            if is_param:
                saved = old.detach().clone()
                with torch.no_grad():
                    old.fill_(value)
                def restore():
                    with torch.no_grad():
                        old.copy_(saved)
                return restore
            else:
                setattr(core, attr, value)
                return lambda: setattr(core, attr, old)
        T[name] = apply

    attr_toggle('rbma_off', 'lambda_bias', 0.0, is_param=True)
    attr_toggle('router_off', 'learned_router_enable', False)
    attr_toggle('ctd_off', 'class_token_decoder_enable', False)
    attr_toggle('sdc_off', 'sdc_enable', False)
    attr_toggle('temp_off', 'rbma_log_temp', 0.0, is_param=True)
    attr_toggle('cons_off', 'lambda_cons', 0.0, is_param=True)
    attr_toggle('amf_uniform', 'amf_mode', 'uniform')
    # [P34 ReliaDINO] fusion 서브모듈 위 토글 (없으면 자동 skip)
    fus = getattr(core, 'fusion', None)
    if fus is not None:
        def fus_toggle(name, attr, value, is_param=False):
            if not hasattr(fus, attr) or getattr(fus, attr) is None:
                return
            def apply():
                old = getattr(fus, attr)
                if is_param:
                    saved = old.detach().clone()
                    with torch.no_grad():
                        old.fill_(value)
                    def restore():
                        with torch.no_grad():
                            old.copy_(saved)
                    return restore
                setattr(fus, attr, value)
                return lambda: setattr(fus, attr, old)
            T[name] = apply
        fus_toggle('p34_bias_off', 'lambda1', 0.0, is_param=True)      # B_cal attn-bias
        fus_toggle('p34_cons_off', 'lambda2', 0.0, is_param=True)      # B_cons 2차 항
        fus_toggle('p34_gate_off', 'gate_enable', False)               # reliability gate
        fus_toggle('p34_veto_off', 'veto_floor', False)                # veto floor
        fus_toggle('p34_calib_off', 'calibrate', False)                # temperature 보정
        fus_toggle('p36_router_off', 'router_alpha', 0.0, is_param=True)  # [P36] router residual 제거
        if getattr(fus, 'p44_validity_renorm', False):
            # [P44-V1] presence 재정규화 = P44에서 **추론 경로에 걸리는 유일한**
            # 항목이라 A/B 토글이 의미를 갖는다. B-1(gradient 통합)·B-2(peer 증류
            # 손실)·B-3(입력 마스킹)·P45(style 일관성)는 전부 **학습 전용**이라
            # eval 토글이 정의상 Δ=0 → 등록하지 않는다(07-21 감사: 죽은 토글 행이
            # "기여 없음" 오판을 만든다).
            fus_toggle('p44_validity_off', 'p44_validity_renorm', False)
        cefr = getattr(fus, 'cefr', None)
        if cefr is not None and hasattr(cefr, 'a'):
            def _cefr_apply():
                old = cefr.a
                saved = old.detach().clone()
                with torch.no_grad():
                    old.fill_(-20.0)          # σ(a)→0 = CEFR blend 차단
                def restore():
                    with torch.no_grad():
                        old.copy_(saved)
                return restore
            T['p37_cefr_off'] = _cefr_apply

    # [P38] MaskQueryLite semantic 잔차 차단 (logits += beta·sem_q → beta=0)
    # 감사 2026-07-21: P39 arbiter 활성 모델에서는 beta 경로가 미사용이라
    # 이 토글이 항상 Δ=0 → "m2f 기여 없음"으로 오판됨. beta 경로가 실제
    # 결선일 때(arb_lambda 부재)만 등록.
    m2f = getattr(core, 'm2f', None)
    if getattr(core, 'arb_lambda', None) is not None:
        m2f_beta_live = None      # arbiter가 β를 대체 — p38_m2f_off 무의미
    else:
        m2f_beta_live = m2f
    if m2f_beta_live is not None and hasattr(m2f_beta_live, 'beta'):
        m2f = m2f_beta_live
        def _m2f_apply():
            old = m2f.beta
            saved = old.detach().clone()
            with torch.no_grad():
                old.fill_(0.0)
            def restore():
                with torch.no_grad():
                    old.copy_(saved)
                return None
            return restore
        T['p38_m2f_off'] = _m2f_apply

    # [P39] Dual-Path Compete (det_module_ablation.py와 동일 계약)
    # 감사 2026-07-21: 플래그 attr는 전 세대 모델에 존재하므로 attr 존재만으로
    # 등록하면 P38 이하 ckpt에서 Δ=0 no-op 행이 생겨 "기여 없음"으로 오판됨.
    # 해당 모듈이 실재할 때만 등록.
    if getattr(core, 'arb_lambda', None) is not None:
        attr_toggle('p39_query_off', 'p39_query_off', True)
        # ⚠️ 해석 주의: p39_dense_off는 다른 토글과 달리 "모듈을 끈 효과"가 아니라
        # **쿼리 단독 성능**을 읽는다(dense FPN 기여 제거 → logits = q_scaled).
        # 표의 '+면 기여' 문구를 그대로 적용하지 마라 — Δ가 크게 +여도 정상이며,
        # p39_query_off(Δ≈0)와 짝지어 읽어야 진단이 확정된다.
        attr_toggle('p39_dense_off', 'p39_dense_off', True)
    # trunk_xattn = [A/B trunk] FUSION.TRUNK: xattn 팔. 같은 플래그가 두 구현을
    # 모두 끄므로(_apply_trunk_exp) 여기서 함께 등록해야 xattn ckpt에서도 잰다.
    if (getattr(core, 'trunk_exp', None) is not None
            or getattr(core, 'trunk_xattn', None) is not None):
        attr_toggle('p39_trunkexp_off', 'p39_trunkexp_off', True)
    if m2f is not None:
        def m2f_toggle(name, attr, value):
            if not hasattr(m2f, attr) or getattr(m2f, attr) is None:
                return
            def apply():
                old = getattr(m2f, attr)
                setattr(m2f, attr, value)
                return lambda: setattr(m2f, attr, old)
            T[name] = apply
        m2f_toggle('p39_modalsrc_off', 'use_modal_src', False)  # V2 -> fused-only
        m2f_toggle('p39_anchored_off', 'anchored', False)       # V3 -> free queries only

    # [P43] PanopticDual. LATERAL feeds the shared trunk -> a real semantic Δ.
    # The mask-cls head, by design, does NOT touch the semantic logits (it is an
    # independent primary loss), so `p43_m2f_off` can only move mIoU when the
    # run is configured to decode semantics from the queries. Registering it
    # unconditionally would print a guaranteed Δ=0 row and be misread as "dead
    # module" — the exact false positive this tool warns about — so it is
    # registered only when the head is actually on the eval semantic path.
    if getattr(core, 'p43_lateral', None) is not None:
        attr_toggle('p43_lateral_off', 'p43_lateral_off', True)
    if (getattr(core, 'p43', None) is not None
            and str(getattr(core, 'p43_sem_source', 'pixel')) != 'pixel'):
        attr_toggle('p43_m2f_off', 'p43_m2f_off', True)
    # [SGA] 구조 안내 어댑터 off: 인코더에서 어댑터를 떼고(hook 이 블록 출력을 그대로
    # 통과시킨다) 모델의 stem 안내 준비도 함께 끈다. 둘 중 하나만 끄면 안내 없이
    # 어댑터가 불리거나 쓰지 않는 stem 을 한 번 더 돈다. 어댑터가 예측에 실제로
    # 기여하는지(미배선·no-op 조기 검출) 보는 토글이며 어댑터가 붙은 모델에만 등록된다.
    _enc = getattr(core, 'encoder', None)
    if _enc is not None and getattr(_enc, 'sga', None) is not None:
        def _sga_off():
            saved = (_enc.sga, core._sga_on)
            _enc.sga = None
            core._sga_on = False

            def restore():
                _enc.sga = saved[0]
                core._sga_on = saved[1]
            return restore
        T['sga_off'] = _sga_off
        # [SGA] 센서별 실행-중 건너뛰기 토글(분석용). _enc._sga_skip_modal 에 인덱스를
        # 넣어 그 센서에만 어댑터를 끈다(구조 특징 S 는 그대로 — 잔차만 뺀다). restore 는
        # 원래 집합으로 되돌린다. 실제로 걸리는 센서(applies_to True)만 등록한다.
        _sga = _enc.sga
        if _sga.rel_head != 'none':
            def _rel_toggle(mode):
                def apply():
                    saved = (_sga._rel_mode, _sga._rel_oracle_missing)
                    _sga._rel_mode = mode
                    if mode == 'oracle':
                        _sga._rel_oracle_missing = frozenset(zero_idx)
                    def restore():
                        _sga._rel_mode, _sga._rel_oracle_missing = saved
                    return restore
                return apply
            T['sga_rel_uniform'] = _rel_toggle('uniform')
            if zero_idx:
                T['sga_rel_oracle'] = _rel_toggle('oracle')
        if _sga.exchange == 'guided' and zero_idx:
            def _route_oracle():
                saved = _sga._route_oracle_missing
                _sga._route_oracle_missing = frozenset(zero_idx)
                def restore():
                    _sga._route_oracle_missing = saved
                return restore
            T['sga_xchg_oracle'] = _route_oracle
        if _sga.exchange != 'none':
            def _sga_xchg_off():
                saved = _sga._xchg_off
                _sga._xchg_off = True
                def restore():
                    _sga._xchg_off = saved
                return restore
            T['sga_xchg_off'] = _sga_xchg_off
        if _sga.res_gate != 'none':
            def _sga_gate_off():
                saved = _sga._gate_off
                _sga._gate_off = True
                def restore():
                    _sga._gate_off = saved
                return restore
            T['sga_gate_off'] = _sga_gate_off
        _modal_names = list(getattr(core, 'modalities', []))

        def _make_skip(idxset):
            def _apply():
                saved = _enc._sga_skip_modal
                _enc._sga_skip_modal = frozenset(set(saved) | set(idxset))

                def restore():
                    _enc._sga_skip_modal = saved
                return restore
            return _apply

        for _si, _nm in enumerate(_modal_names):
            if not _sga.applies_to(_si):
                continue
            T[f'sga_off_{_nm}'] = _make_skip({_si})
        if len(_modal_names) > 1:
            # 첫 센서(인덱스 0)를 뺀 나머지 전부를 끈다(보조 센서 전체 기여 측정).
            T['sga_off_aux'] = _make_skip(set(range(1, len(_modal_names))))
        # [SGA] 지점별 실행-중 건너뛰기 토글(분석용). _enc._sga_skip_point 에 삽입
        # 지점(탭 슬롯 인덱스)을 넣어 그 지점의 잔차만 끈다. restore 는 원래 집합으로
        # 되돌린다. 센서용 _make_skip 과 같은 모양의 helper 를 쓴다.
        _n_points = len(_enc.tap_layers)

        def _make_skip_point(idxset):
            def _apply():
                saved = _enc._sga_skip_point
                _enc._sga_skip_point = frozenset(set(saved) | set(idxset))

                def restore():
                    _enc._sga_skip_point = saved
                return restore
            return _apply

        for _k in range(_n_points):
            T[f'sga_off_p{_k}'] = _make_skip_point({_k})
        if _n_points > 1:
            # 마지막 지점을 뺀 나머지 전부를 끈다(마지막 지점만 남긴다).
            T['sga_off_mid'] = _make_skip_point(set(range(_n_points - 1)))
    # [DRN-261222-02] 희소 센서 주입 off: 인코더가 희소 토큰을 블록에 더하지 않도록
    # _sparse_skip 을 켠다. 주입기가 붙은 모델에만 등록한다(주입이 예측에 실제로
    # 기여하는지 — 미배선·no-op 조기 검출).
    if _enc is not None and getattr(_enc, 'sparse_inject', None) is not None:
        def _sparse_inject_off():
            saved = _enc._sparse_skip
            _enc._sparse_skip = True

            def restore():
                _enc._sparse_skip = saved
            return restore
        T['sparse_inject_off'] = _sparse_inject_off
    # [DRN-261229-01] 얕은 블록 토큰 잔차 ON/OFF — 모듈이 있을 때만 등록한다.
    _dt = getattr(core, 'depth_tokens', None)
    if _dt is not None:
        def _depth_tokens_off():
            saved = _dt._skip
            _dt._skip = True

            def restore():
                _dt._skip = saved
            return restore
        T['depth_tokens_off'] = _depth_tokens_off
    return T


def miou_of(cf):
    C = cf.shape[0]
    return float(np.nanmean([cf[c, c] / max(1, cf[c, :].sum() + cf[:, c].sum() - cf[c, c])
                             for c in range(C)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--dataset-root', default=None)
    ap.add_argument('--conditions', default='night')
    ap.add_argument('--split', default='test', help="MUSES는 GT 있는 'val' 사용")
    ap.add_argument('--max-imgs', type=int, default=40)
    ap.add_argument('--toggles', default='rbma_off,router_off,ctd_off,sdc_off,temp_off,cons_off,amf_uniform')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--zero-modals', default='',
                    help='쉼표로 구분한 센서 이름 — 이 센서들의 입력을 0 으로 채운 채 base 와 모든 '
                         'toggle 을 돌린다(결측 조합에서 모듈 기여를 볼 때). 이름은 DATASET.MODALS 에 '
                         '있어야 한다. 주지 않으면 동작이 이전과 같다.')
    ap.add_argument('--viz-num', type=int, default=0,
                    help='condition당 N장: toggle 전후 비교 패널 저장 (RGB/GT/pred_base/pred_off/불일치맵)')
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
    _modals = list(ds_cfg.get('MODALS', []))
    zero_names = [z.strip() for z in args.zero_modals.split(',') if z.strip()]
    _bad = [z for z in zero_names if z not in _modals]
    if _bad:
        ap.error(f"--zero-modals 이름 {_bad} 이(가) DATASET.MODALS {_modals} 에 없다")
    zero_idx = [_modals.index(z) for z in zero_names]
    device = torch.device(cfg['DEVICE'])
    V.setup_cudnn()
    isz = cfg.get('TEST', {}).get('IMAGE_SIZE', cfg['EVAL']['IMAGE_SIZE'])
    transform = V.get_val_augmentation(isz, dataset_cfg=ds_cfg)
    model = V.load_model(cfg, Path(args.model_path), device)
    model.eval()
    core = model.module if hasattr(model, 'module') else model

    toggles = make_toggles(core, zero_idx)
    req = [t.strip() for t in args.toggles.split(',') if t.strip()]
    avail = [t for t in req if t in toggles]
    skipped = [t for t in req if t not in toggles]
    report = {'model': Path(args.model_path).stem, 'toggles_available': avail,
              'toggles_skipped_no_attr': skipped, 'conditions': {}}
    if zero_names:
        report['zero_modals'] = zero_names
        print(f"[module_ablation] zero modals={zero_names}")
    print(f"[module_ablation] available={avail} skipped={skipped}")

    for cond in [c.strip() for c in args.conditions.split(',') if c.strip()]:
        ds_cfg['CASE'] = cond
        dataset, _ = V.create_dataset(ds_cfg, args.split, transform, args.split, macvi=False, eval_day=False)
        C = len(dataset.CLASSES); CLASSES = list(dataset.CLASSES)
        ign = getattr(dataset, 'ignore_label', 255)
        n = min(args.max_imgs, len(dataset))
        cf = {k: np.zeros((C, C), np.int64) for k in ['base'] + avail}
        feat_cos = {k: 0.0 for k in avail}
        feat_rel = {k: 0.0 for k in avail}
        agree = {k: 0.0 for k in avail}
        for idx in range(n):
            _s = dataset[idx]
            images, label = _s[0], _s[1]
            imgs = [im.unsqueeze(0).to(device) for im in images]
            if zero_idx:
                imgs = zero_fill(imgs, zero_idx)   # base 와 모든 toggle 이 같은 0-채움 입력을 쓴다
            gt = rs_nn(torch.as_tensor(np.asarray(label)).to(device), WR).cpu().numpy()
            valid = gt != ign
            with torch.no_grad():
                out = model(imgs, multimask_output=True)
            base_pred = rs_nn(out[0][0].argmax(0), WR).cpu().numpy()
            base_feat = out[1][0].detach().float()
            np.add.at(cf['base'], (gt[valid], base_pred[valid]), 1)
            viz_preds = {}
            for k in avail:
                restore = toggles[k]()
                try:
                    with torch.no_grad():
                        o2 = model(imgs, multimask_output=True)
                finally:
                    if restore:
                        restore()
                p2 = rs_nn(o2[0][0].argmax(0), WR).cpu().numpy()
                f2 = o2[1][0].detach().float()
                np.add.at(cf[k], (gt[valid], p2[valid]), 1)
                a, b = base_feat.flatten(), f2.flatten()
                feat_cos[k] += F.cosine_similarity(a[None], b[None]).item()
                feat_rel[k] += (a - b).norm().item() / max(b.norm().item(), 1e-8)
                agree[k] += float((p2[valid] == base_pred[valid]).mean())
                if idx < args.viz_num:
                    viz_preds[k] = p2
            # [항목③ 시각화] toggle 전후 비교 패널 (모듈이 예측을 '어디서' 바꾸는지)
            if idx < args.viz_num and viz_preds:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                K = len(viz_preds)
                fig, axes = plt.subplots(K, 5, figsize=(19, 3.6 * K), squeeze=False)
                rgb = images[0].permute(1, 2, 0).cpu().numpy()
                rgb = (rgb - rgb.min()) / max(rgb.max() - rgb.min(), 1e-6)
                gt_show = np.where(gt == ign, -1, gt)
                for r, (k, p2) in enumerate(viz_preds.items()):
                    dis = ((p2 != base_pred) & valid)
                    for c, (im, ttl, kw) in enumerate([
                            (rgb, 'RGB', {}),
                            (gt_show, 'GT', dict(cmap='tab20', vmin=-1, vmax=C - 1)),
                            (base_pred, 'pred (module ON)', dict(cmap='tab20', vmin=-1, vmax=C - 1)),
                            (p2, f'pred ({k})', dict(cmap='tab20', vmin=-1, vmax=C - 1)),
                            (dis, f'disagree {dis.mean()*100:.1f}%', dict(cmap='Reds'))]):
                        axes[r, c].imshow(im, **kw)
                        axes[r, c].set_title(ttl, fontsize=9)
                        axes[r, c].axis('off')
                fig.suptitle(f'{cond} #{idx} — module A/B', fontsize=11)
                fig.tight_layout()
                vdir = Path(args.out + '_viz'); vdir.mkdir(parents=True, exist_ok=True)
                fig.savefig(vdir / f'{cond}_{idx:03d}.png', dpi=110)
                plt.close(fig)
        base_iou = np.array([cf['base'][c, c] / max(1, cf['base'][c, :].sum()
                             + cf['base'][:, c].sum() - cf['base'][c, c]) for c in range(C)])
        res = {'n': n, 'base_miou': round(miou_of(cf['base']) * 100, 2), 'toggles': {}}
        for k in avail:
            iou_k = np.array([cf[k][c, c] / max(1, cf[k][c, :].sum()
                              + cf[k][:, c].sum() - cf[k][c, c]) for c in range(C)])
            d = (base_iou - iou_k) * 100      # +면 모듈이 기여(끄면 하락)
            top = np.argsort(-np.abs(d))[:6]
            res['toggles'][k] = {
                'miou_delta_when_off': round((miou_of(cf['base']) - miou_of(cf[k])) * 100, 2),
                'fused_feat_cos': round(feat_cos[k] / n, 4),
                'fused_feat_shift_rel': round(feat_rel[k] / n, 4),
                'pred_agreement': round(agree[k] / n, 4),
                'top_class_deltas': {CLASSES[c]: round(float(d[c]), 2) for c in top},
            }
        report['conditions'][cond] = res
        print(f"[module_ablation] {cond}: base={res['base_miou']} " + '  '.join(
            f"{k}:Δ={v['miou_delta_when_off']:+.2f}" for k, v in res['toggles'].items()), flush=True)

    Path(args.out + '.json').write_text(json.dumps(report, indent=1))
    lines = [f"# Module ablation (A/B) — `{report['model']}`",
             "- `miou_delta_when_off` **+면 모듈이 기여** (끄니 하락). `pred_agreement`≈1 &"
             " `feat_cos`≈1이면 모듈이 사실상 no-op (ISSUE-022류 죽은 모듈 감지).", ""]
    if zero_names:
        lines.insert(1, f"- zero modals: {', '.join(zero_names)} (이 센서들의 입력을 0 으로 채운 채 측정)")
    for cond, cd in report['conditions'].items():
        lines += [f"## {cond} (n={cd['n']}, base mIoU {cd['base_miou']})",
                  "| toggle | ΔmIoU(off) | feat cos | feat shift | pred agree | top class Δ |",
                  "|---|---|---|---|---|---|"]
        for k, v in cd['toggles'].items():
            tc = ', '.join(f"{c}:{x:+.1f}" for c, x in v['top_class_deltas'].items())
            lines.append(f"| {k} | {v['miou_delta_when_off']:+.2f} | {v['fused_feat_cos']} "
                         f"| {v['fused_feat_shift_rel']} | {v['pred_agreement']} | {tc} |")
        lines.append("")
    Path(args.out + '.md').write_text('\n'.join(lines))
    print(f"[module_ablation] wrote {args.out}.json / .md")


if __name__ == '__main__':
    main()
