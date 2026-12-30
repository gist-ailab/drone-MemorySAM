#!/usr/bin/env python3
"""tools/probe_sensor_reliance.py — 센서 의존 기제 측정기.

학습이 끝난 ReliaDINO 체크포인트에서 세 가지를 잰다.
1. 센서 하나가 손상(0 채움·부분 결측)됐을 때 모델 안의 "센서 무게"가 어떻게
   변하는가 — 고해상 경로(MODEL.HIRES_ADAPTER.SENSOR_SELECT)의 stem/tap 선택 무게와
   구조 안내 어댑터(MODEL.SGA)의 센서 선택 무게를 조건별로 읽어 clean 대비 비를 낸다.
2. 한 센서의 손상이 다른 센서의 백본 마지막 특징으로 새는가(누출) — 센서별 인코더
   출력을 forward hook 으로 모아, 손상 조건에서 각 센서 특징이 clean 대비 얼마나
   변했는지(상대 L2)를 M×M 행렬로 낸다. 대각(i=j)은 손상된 센서 자신, 비대각(i≠j)이
   누출이다.
3. SGA 가 센서별로 내는 오프셋·변조 안내의 차이와, 한 센서의 손상에 따른
   다른 센서 안내의 clean 대비 상대 변화를 잰다.

모델·데이터 준비는 평가 하네스(val.py)를 그대로 재사용한다(val.py 등 가드 대상 파일은
수정하지 않는다). 손상 주입은 tools/missing_modality_eval.py 의 zero_fill·rmm_degrade 를
import 해서 쓰므로 입력 공간이 결측 모달 평가기와 완전히 같다.

실행 예:
  PYTHONPATH=semseg/models/sam2:. python tools/probe_sensor_reliance.py \
    --cfg configs/eval/<평가 config>.yaml --model_path <val-best.pth> \
    --out /drone_nas/.../analysis_logs/<model>_sensor_reliance_YYYYMMDD \
    --split test --max-imgs 200 --rmm-ratio 0.5 --seed 0 --gpu 0

주의: --dataset-root 로 DATASET.ROOT 를 바꿀 수 있고, cfg['DATASET']['PHYSAUG'] 가
dict 이면 ENABLE 을 False 로 끈다. 장치는 cfg['DEVICE'] 를 따르며 cpu 에서도 돈다.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import os as _os, sys as _sys
if '--gpu' in _sys.argv[:-1]:  # torch 를 불러오기 전에 정해야 먹는다. 이미 지정된 GPU 는 덮어쓰지 않는다
    _os.environ.setdefault('CUDA_VISIBLE_DEVICES', _sys.argv[_sys.argv.index('--gpu') + 1])
import torch

# 리포 루트를 path 에 추가해 val.py / tools 하위 모듈을 import 한다.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# 손상 주입은 결측 모달 평가기 것을 그대로 쓴다(새로 구현하지 않는다).
from tools.missing_modality_eval import zero_fill, rmm_degrade  # noqa: E402

CLEAN_ID = "clean"


# ===========================================================================
# stash 읽기 — 평가 모드에서 모델 내부에 쌓인 센서 무게/오프셋을 numpy 로 뽑는다.
# 꺼져 있으면(None) None 을 돌려준다. 센서 축 n = len(modal_indices).
# ===========================================================================
def _read_stem_sel(core):
    """고해상 stem 선택 무게. 레벨마다 (B,n,Hk,Wk) → (B,Hk,Wk) 평균 → (레벨, n)."""
    sel = getattr(getattr(core, "hires", None), "_last_stem_sel", None)
    if sel is None:
        return None
    return np.stack(
        [t.detach().float().mean(dim=(0, 2, 3)).cpu().numpy() for t in sel], axis=0)


def _read_tap_attn(core):
    """tap extractor 별 센서 attn 질량 (n_extractors, B, n) → B 평균 → (n_extractors, n)."""
    attn = getattr(getattr(core, "hires", None), "_last_tap_attn", None)
    if attn is None:
        return None
    return attn.detach().float().mean(dim=1).cpu().numpy()


def _read_sga_sel(core):
    """SGA 센서 선택 무게. 레벨마다 (B,n,Hk,Wk) → 평균 → (레벨, n)."""
    sga = getattr(getattr(core, "encoder", None), "sga", None)
    sel = getattr(sga, "_last_sel", None) if sga is not None else None
    if sel is None:
        return None
    return np.stack(
        [t.detach().float().mean(dim=(0, 2, 3)).cpu().numpy() for t in sel], axis=0)


def _read_sga_offset(core):
    """SGA 지점별 오프셋 절댓값 평균. 길이 4 의 리스트(원소 None 은 NaN)."""
    sga = getattr(getattr(core, "encoder", None), "sga", None)
    off = getattr(sga, "_last_offset_absmean", None) if sga is not None else None
    if off is None:
        return None
    return [float("nan") if v is None else float(v) for v in off]


def _read_sga_guidance(sga, apply_indices):
    """완전한 센서×지점 om stash 만 읽어 안내 통계와 CPU 사본을 돌려준다."""
    om_stash = getattr(sga, "_last_om", None)
    if not apply_indices or not isinstance(om_stash, dict):
        return None
    keys = [(s, k) for s in apply_indices for k in range(4)]
    if any(om_stash.get(key) is None for key in keys):
        return None

    om = {key: om_stash[key].detach().float().cpu() for key in keys}
    off = np.array([[float(om[s, k][:, :18].abs().mean()) for k in range(4)]
                    for s in apply_indices], dtype=np.float64)
    mod = np.array([[float((2 * torch.sigmoid(om[s, k][:, 18:27])).mean())
                     for k in range(4)] for s in apply_indices], dtype=np.float64)
    spread = np.full(4, np.nan, dtype=np.float64)
    if len(apply_indices) > 1:
        for k in range(4):
            offsets = torch.stack([om[s, k][:, :18] for s in apply_indices])
            denom = float(offsets.abs().mean())
            if denom != 0:
                spread[k] = float(offsets.std(dim=0).mean()) / denom
    return off, mod, spread, om


def _sga_guidance_response(clean_om, cond_om, apply_indices, modulation):
    """네 지점을 이어 붙인 안내의 센서별 clean 대비 상대 L2."""
    resp = np.empty(len(apply_indices), dtype=np.float64)
    for pos, s in enumerate(apply_indices):
        def _vector(om):
            parts = [om[s, k][:, 18:27] if modulation else om[s, k][:, :18]
                     for k in range(4)]
            if modulation:
                parts = [2 * torch.sigmoid(part) for part in parts]
            return torch.cat([part.reshape(-1) for part in parts])

        v0 = _vector(clean_om)
        v1 = _vector(cond_om)
        resp[pos] = float((v1 - v0).norm()) / (float(v0.norm()) + 1e-12)
    return resp


# ===========================================================================
# 한 이미지 측정 (데이터셋 없이 가짜 모델로 시험 가능 — 스모크가 직접 호출)
# ===========================================================================
def probe_one(model, core, base_list, modal_names, rmm_ratio, generator):
    """한 이미지의 base 입력 리스트에 대해 clean·zero_j·rmm_j 전 조건을 돌려
    센서 무게·오프셋·누출을 측정한 dict 를 돌려준다.

    hook 설치·제거를 여기서 한다(끝날 때 try/finally 로 반드시 제거). 조건마다
    torch.no_grad() 로 forward 한 번. 측정은 forward 직후에 읽는다.

    누출: core.encoder 에 forward hook 을 걸어 호출마다 출력(튜플이면 첫 원소)을
    모은다. forward 한 번에 호출 수가 정확히 M 이어야 한다. 아니면 그 조건의 누출을
    "측정 불가"로 두고 나머지 측정은 계속한다.
    """
    M = len(modal_names)
    encoder = getattr(core, "encoder", None)
    sga = getattr(encoder, "sga", None)
    missing = object()
    original_stash = getattr(sga, "stash_guidance", missing)
    apply_indices = tuple(getattr(sga, "apply_indices", ()))

    captured = []

    def _hook(_module, _inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        captured.append(t.detach().float())

    conditions = [(CLEAN_ID, list(base_list))]
    for j in range(M):
        conditions.append((f"zero_{modal_names[j]}", zero_fill(base_list, [j])))
    for j in range(M):
        conditions.append(
            (f"rmm_{modal_names[j]}", rmm_degrade(base_list, [j], rmm_ratio, generator)))

    out = {
        "n_calls": {},
        "stem_sel": {},
        "tap_attn": {},
        "sga_sel": {},
        "sga_offset_absmean": {},
        "sga_guide_off": {},
        "sga_guide_mod": {},
        "sga_guide_spread": {},
        "sga_guide_resp_off": {},
        "sga_guide_resp_mod": {},
        "leak": {},           # 조건 → 센서 i 별 상대 L2 (ndarray(M)) 또는 None
        "leak_reason": {},    # 조건 → 측정 불가 사유(문자열) 또는 None
    }

    handle = encoder.register_forward_hook(_hook) if encoder is not None else None
    try:
        if original_stash is not missing:
            sga.stash_guidance = True
        clean_feats = None
        clean_calls_ok = False
        clean_om = None
        for cid, imgs in conditions:
            captured.clear()
            with torch.no_grad():
                model(imgs, multimask_output=True)
            feats = list(captured)
            # [SGA 값 교환] 교환이 켜진 모델은 센서 루프 전에 어댑터 없는 사전 패스를 한 번 더
            # 돌아 인코더 호출이 적용 센서 수만큼 늘어난다. 누출은 본 루프(뒤의 M 개)로 잰다.
            if (getattr(sga, "exchange", "none") != "none"
                    and len(feats) == M + len(apply_indices)):
                feats = feats[-M:]
            n_calls = len(feats)

            out["n_calls"][cid] = n_calls
            out["stem_sel"][cid] = _read_stem_sel(core)
            out["tap_attn"][cid] = _read_tap_attn(core)
            out["sga_sel"][cid] = _read_sga_sel(core)
            out["sga_offset_absmean"][cid] = _read_sga_offset(core)
            guidance = (_read_sga_guidance(sga, apply_indices)
                        if original_stash is not missing else None)
            out["sga_guide_off"][cid] = guidance[0] if guidance is not None else None
            out["sga_guide_mod"][cid] = guidance[1] if guidance is not None else None
            out["sga_guide_spread"][cid] = guidance[2] if guidance is not None else None
            out["sga_guide_resp_off"][cid] = None
            out["sga_guide_resp_mod"][cid] = None
            if cid == CLEAN_ID:
                clean_om = guidance[3] if guidance is not None else None
            elif clean_om is not None and guidance is not None:
                out["sga_guide_resp_off"][cid] = _sga_guidance_response(
                    clean_om, guidance[3], apply_indices, modulation=False)
                out["sga_guide_resp_mod"][cid] = _sga_guidance_response(
                    clean_om, guidance[3], apply_indices, modulation=True)

            if cid == CLEAN_ID:
                if n_calls == M:
                    clean_feats = feats
                    clean_calls_ok = True
                    out["leak"][cid] = None
                    out["leak_reason"][cid] = None
                else:
                    out["leak"][cid] = None
                    out["leak_reason"][cid] = f"측정 불가(호출 수 {n_calls})"
                continue

            # 손상 조건의 누출: clean 과 조건 둘 다 호출 수가 M 이어야 잰다.
            if not clean_calls_ok:
                out["leak"][cid] = None
                out["leak_reason"][cid] = "측정 불가(clean 호출 수 불일치)"
            elif n_calls != M:
                out["leak"][cid] = None
                out["leak_reason"][cid] = f"측정 불가(호출 수 {n_calls})"
            else:
                rel = np.empty(M, dtype=np.float64)
                for i in range(M):
                    t0 = clean_feats[i]
                    t1 = feats[i]
                    denom = float(t0.norm()) + 1e-12
                    rel[i] = float((t1 - t0).norm()) / denom
                out["leak"][cid] = rel
                out["leak_reason"][cid] = None
    finally:
        if original_stash is not missing:
            sga.stash_guidance = original_stash
        if handle is not None:
            handle.remove()
    return out


# ===========================================================================
# 누적기 — 이미지별 dict 를 받아 조건별 평균과 파생 값을 낸다(텐서를 쌓지 않는다).
# ===========================================================================
class Accumulator:
    """probe_one 의 이미지별 dict 를 원소별 nan-인지 누적해 평균을 낸다."""

    _WEIGHTS = ("stem_sel", "tap_attn", "sga_sel")
    _GUIDES = ("sga_guide_off", "sga_guide_mod", "sga_guide_spread",
               "sga_guide_resp_off", "sga_guide_resp_mod")

    def __init__(self, modal_names, modal_indices, sga_apply_indices=()):
        self.modal_names = list(modal_names)
        self.modal_indices = tuple(modal_indices)
        self.sga_apply_indices = tuple(sga_apply_indices)
        self.sga_apply_modals = [self.modal_names[i] for i in self.sga_apply_indices]
        self.M = len(self.modal_names)
        self._sum = {}          # (measure, cid) → ndarray
        self._cnt = {}          # (measure, cid) → ndarray(같은 shape, 원소별 표본 수)
        self._calls = {}        # cid → set(관측된 인코더 호출 수)
        self._leak_reason = {}  # cid → 사유(최초 1회)
        self.n_images = 0

    def _acc(self, measure, cid, arr):
        if arr is None:
            return
        arr = np.asarray(arr, dtype=np.float64)
        mask = ~np.isnan(arr)
        key = (measure, cid)
        if key not in self._sum:
            self._sum[key] = np.zeros_like(arr)
            self._cnt[key] = np.zeros(arr.shape, dtype=np.float64)
        self._sum[key][mask] += arr[mask]
        self._cnt[key][mask] += 1.0

    def add(self, per_image):
        self.n_images += 1
        for cid, n in per_image["n_calls"].items():
            self._calls.setdefault(cid, set()).add(int(n))
        for measure in ("stem_sel", "tap_attn", "sga_sel", "sga_offset_absmean") + self._GUIDES:
            for cid, arr in per_image[measure].items():
                self._acc(measure, cid, arr)
        for cid, rel in per_image["leak"].items():
            self._acc("leak", cid, rel)
        for cid, reason in per_image["leak_reason"].items():
            if reason is not None and cid not in self._leak_reason:
                self._leak_reason[cid] = reason

    # --- 평균 ---------------------------------------------------------------
    def mean(self, measure, cid):
        """원소별 표본 평균. 표본이 없으면(=측정 불가) None."""
        key = (measure, cid)
        if key not in self._sum or not np.any(self._cnt[key] > 0):
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = self._sum[key] / self._cnt[key]
        avg = np.where(self._cnt[key] > 0, avg, np.nan)
        return avg

    def _cond_ids(self, prefix):
        return [f"{prefix}_{name}" for name in self.modal_names]

    def available(self, measure):
        return any(self.mean(measure, cid) is not None
                   for cid in [CLEAN_ID] + self._cond_ids("zero") + self._cond_ids("rmm"))

    # --- 파생: 무게 비 -------------------------------------------------------
    def weight_ratio(self, measure):
        """센서 j(modal_names 순서)의 손상 조건 무게 / clean 무게(레벨 평균).

        센서 j 가 modal_indices 의 pos 번째면 비 = mean_level( w_cond[:,pos] / w_clean[:,pos] ).
        j 가 modal_indices 에 없으면 null. clean 무게가 0 인 원소는 나눌 수 없어 null.
        반환 {"ratio_zero": [...], "ratio_rmm": [...], "n_sensors_halved": int|None}.
        """
        clean = self.mean(measure, CLEAN_ID)
        if clean is None:
            return None

        def _ratio(cond_prefix):
            vals = []
            for j, name in enumerate(self.modal_names):
                if j not in self.modal_indices:
                    vals.append(None)
                    continue
                pos = self.modal_indices.index(j)
                cond = self.mean(measure, f"{cond_prefix}_{name}")
                if cond is None:
                    vals.append(None)
                    continue
                num = cond[:, pos]
                den = clean[:, pos]
                with np.errstate(invalid="ignore", divide="ignore"):
                    per_level = np.where(den != 0, num / den, np.nan)
                r = float(np.nanmean(per_level)) if np.any(~np.isnan(per_level)) else float("nan")
                vals.append(r)
            return vals

        ratio_zero = _ratio("zero")
        ratio_rmm = _ratio("rmm")
        halved = sum(1 for v in ratio_zero
                     if v is not None and not math.isnan(v) and v <= 0.5)
        return {"ratio_zero": ratio_zero, "ratio_rmm": ratio_rmm,
                "n_sensors_halved": halved}

    # --- 파생: 누출 행렬 -----------------------------------------------------
    def leak_matrix(self, cond_prefix):
        """조건 종류(zero|rmm)별 M×M 행렬(행=손상 센서 j, 열=관찰 센서 i)과
        비대각(i≠j) 평균·최댓값. 전부 측정 불가면 None."""
        M = self.M
        mat = [[None] * M for _ in range(M)]
        any_row = False
        for j, name in enumerate(self.modal_names):
            row = self.mean("leak", f"{cond_prefix}_{name}")
            if row is None:
                continue
            any_row = True
            for i in range(M):
                v = float(row[i])
                mat[j][i] = None if math.isnan(v) else v
        if not any_row:
            return None
        offdiag = [mat[j][i] for j in range(M) for i in range(M)
                   if i != j and mat[j][i] is not None]
        off_mean = float(np.mean(offdiag)) if offdiag else None
        off_max = float(np.max(offdiag)) if offdiag else None
        return {"matrix": mat, "offdiag_mean": off_mean, "offdiag_max": off_max}

    # --- 집계 ---------------------------------------------------------------
    def encoder_calls(self):
        return {cid: sorted(s) for cid, s in self._calls.items()}

    def condition_table(self):
        """조건별 원자료(무게는 레벨·센서 full, 오프셋·누출 포함)."""
        table = {}
        cids = [CLEAN_ID] + self._cond_ids("zero") + self._cond_ids("rmm")
        for cid in cids:
            entry = {}
            for measure in ("stem_sel", "tap_attn", "sga_sel", "sga_offset_absmean") + self._GUIDES:
                m = self.mean(measure, cid)
                entry[measure] = None if m is None else m
            leak = self.mean("leak", cid)
            entry["leak"] = None if leak is None else leak
            entry["leak_reason"] = self._leak_reason.get(cid)
            table[cid] = entry
        return table

    def derived(self):
        d = {"weight_ratio": {}, "leak": {}}
        for measure in self._WEIGHTS:
            d["weight_ratio"][measure] = self.weight_ratio(measure)
        for prefix in ("zero", "rmm"):
            d["leak"][prefix] = self.leak_matrix(prefix)
        return d

    def availability(self):
        return {m: self.available(m)
                for m in ("stem_sel", "tap_attn", "sga_sel", "sga_offset_absmean", "leak")
                + self._GUIDES}


# ===========================================================================
# 출력
# ===========================================================================
def _to_jsonable(obj):
    """numpy·NaN·inf 를 JSON 가능한 값으로 바꾼다(NaN/inf/None → null)."""
    if obj is None:
        return None
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    return obj


def _fmt(v, nd=4):
    if v is None:
        return "해당 없음"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "해당 없음"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _sensor_cols(modal_names, modal_indices):
    """무게 센서 축(modal_indices 순서)의 열 이름 = 해당 센서 이름."""
    cols = []
    for pos, gidx in enumerate(modal_indices):
        if 0 <= gidx < len(modal_names):
            cols.append(modal_names[gidx])
        else:
            cols.append(f"idx{gidx}")
    return cols


def build_summary_md(meta, acc):
    modal_names = acc.modal_names
    modal_indices = acc.modal_indices
    M = acc.M
    L = ["# 센서 의존 기제 측정 — ReliaDINO", ""]
    L.append(f"- cfg: `{meta['cfg']}`")
    L.append(f"- ckpt: `{meta['model_path']}` (md5 `{meta['ckpt_md5']}`)")
    L.append(f"- split: `{meta['split']}` · 이미지 수: {meta['n_images']} · "
             f"rmm_ratio: {meta['rmm_ratio']} · seed: {meta['seed']}")
    L.append(f"- 센서 이름(DATASET.MODALS): `{modal_names}`")
    L.append(f"- 무게 센서 축(modal_indices): `{list(modal_indices)}`")
    L.append("")

    weight_cols = _sensor_cols(modal_names, modal_indices)
    weight_labels = {"stem_sel": "고해상 stem 선택 무게",
                     "tap_attn": "고해상 tap attn 무게",
                     "sga_sel": "SGA 센서 선택 무게"}
    derived = acc.derived()

    L.append("## 1. 무게 종류별 — 조건 × 센서 평균 무게(레벨 평균)와 무게 비")
    L.append("")
    for measure in ("stem_sel", "tap_attn", "sga_sel"):
        L.append(f"### {weight_labels[measure]} (`{measure}`)")
        L.append("")
        if not acc.available(measure):
            L.append("해당 없음")
            L.append("")
            continue
        # 조건 × 센서 평균 무게(레벨 평균)
        L.append("| 조건 | " + " | ".join(weight_cols) + " |")
        L.append("|" + "---|" * (len(weight_cols) + 1))
        cids = [CLEAN_ID] + [f"zero_{n}" for n in modal_names] + [f"rmm_{n}" for n in modal_names]
        for cid in cids:
            m = acc.mean(measure, cid)
            if m is None:
                row_vals = ["해당 없음"] * len(weight_cols)
            else:
                lvl_mean = np.nanmean(m, axis=0)       # (n,)
                row_vals = [_fmt(float(x)) for x in lvl_mean]
            L.append(f"| {cid} | " + " | ".join(row_vals) + " |")
        L.append("")
        # 무게 비
        wr = derived["weight_ratio"].get(measure)
        if wr is None:
            L.append("무게 비: 해당 없음")
            L.append("")
            continue
        L.append("무게 비(손상 센서 자신, clean 대비):")
        L.append("")
        L.append("| 센서 | ratio_zero | ratio_rmm |")
        L.append("|---|---|---|")
        for j, name in enumerate(modal_names):
            L.append(f"| {name} | {_fmt(wr['ratio_zero'][j])} | {_fmt(wr['ratio_rmm'][j])} |")
        L.append("")
        L.append(f"- `n_sensors_halved`(ratio_zero ≤ 0.5): **{wr['n_sensors_halved']}** / {M}")
        L.append("")

    L.append("## 2. 누출 행렬 (행=손상 센서 j, 열=관찰 센서 i, 값=상대 L2)")
    L.append("")
    for prefix, title in (("zero", "0 채움(zero)"), ("rmm", "부분 결측(rmm)")):
        L.append(f"### {title}")
        L.append("")
        lm = derived["leak"].get(prefix)
        if lm is None:
            reason = acc._leak_reason.get(f"{prefix}_{modal_names[0]}") if modal_names else None
            L.append("해당 없음" + (f" ({reason})" if reason else ""))
            L.append("")
            continue
        L.append("| j＼i | " + " | ".join(modal_names) + " |")
        L.append("|" + "---|" * (M + 1))
        for j, name in enumerate(modal_names):
            row = lm["matrix"][j]
            L.append(f"| {name} | " + " | ".join(_fmt(v) for v in row) + " |")
        L.append("")
        L.append(f"- 비대각(i≠j) 평균: {_fmt(lm['offdiag_mean'])} · 최댓값: {_fmt(lm['offdiag_max'])}")
        L.append("")

    L.append("## 3. SGA 오프셋 절댓값 평균 (조건별, 지점 4개)")
    L.append("")
    if not acc.available("sga_offset_absmean"):
        L.append("해당 없음")
        L.append("")
    else:
        L.append("| 조건 | k0 | k1 | k2 | k3 |")
        L.append("|---|---|---|---|---|")
        cids = [CLEAN_ID] + [f"zero_{n}" for n in modal_names] + [f"rmm_{n}" for n in modal_names]
        for cid in cids:
            m = acc.mean("sga_offset_absmean", cid)
            if m is None:
                row_vals = ["해당 없음"] * 4
            else:
                row_vals = [_fmt(float(x)) for x in m]
            L.append(f"| {cid} | " + " | ".join(row_vals) + " |")
        L.append("")

    apply_modals = meta.get("sga_apply_modals", acc.sga_apply_modals)
    apply_indices = acc.sga_apply_indices
    L.append("## 4. SGA 센서별 안내 (정상 입력)")
    L.append("")
    for measure, title in (("sga_guide_off", "오프셋 절댓값 평균"),
                           ("sga_guide_mod", "변조 평균")):
        L.append(f"### {title}")
        L.append("")
        values = acc.mean(measure, CLEAN_ID)
        if values is None or not apply_modals:
            L.append("해당 없음")
        else:
            L.append("| 안내를 받는 센서 | k0 | k1 | k2 | k3 |")
            L.append("|---|---|---|---|---|")
            for pos, name in enumerate(apply_modals):
                L.append(f"| {name} | " + " | ".join(
                    _fmt(float(v)) for v in values[pos]) + " |")
        L.append("")
    spread = acc.mean("sga_guide_spread", CLEAN_ID)
    spread_text = (" · ".join(f"k{k} {_fmt(float(v))}" for k, v in enumerate(spread))
                   if spread is not None else "해당 없음")
    L.append(f"센서 간 오프셋 퍼짐(표준편차 / 절댓값 평균) k0~k3: {spread_text}")
    L.append("")

    L.append("## 5. 안내 반응 (행 = 손상된 센서, 열 = 안내를 받는 센서)")
    L.append("")
    for prefix, title in (("zero", "0 채움"), ("rmm", "부분 결측")):
        L.append(f"### {title}")
        L.append("")
        for measure, label in (("sga_guide_resp_off", "오프셋 반응"),
                               ("sga_guide_resp_mod", "변조 반응")):
            L.append(f"#### {label}")
            L.append("")
            rows = [acc.mean(measure, f"{prefix}_{name}") for name in modal_names]
            if not apply_modals or not any(row is not None for row in rows):
                L.append("해당 없음")
                L.append("")
                continue
            L.append("| 손상된 센서 ＼ 안내를 받는 센서 | " + " | ".join(apply_modals) + " |")
            L.append("|" + "---|" * (len(apply_modals) + 1))
            own, other = [], []
            for j, name in enumerate(modal_names):
                row = rows[j]
                vals = [None if row is None else float(row[pos])
                        for pos in range(len(apply_modals))]
                L.append(f"| {name} | " + " | ".join(_fmt(v) for v in vals) + " |")
                for pos, v in enumerate(vals):
                    if v is not None and math.isfinite(v):
                        (own if j == apply_indices[pos] else other).append(v)
            L.append("")
            own_mean = float(np.mean(own)) if own else None
            other_mean = float(np.mean(other)) if other else None
            L.append(f"자기 자신(행=열) 평균: {_fmt(own_mean)} · "
                     f"다른 센서(행≠열) 평균: {_fmt(other_mean)}")
            L.append("")

    return "\n".join(L)


def write_outputs(out_dir, meta, acc):
    """probe_sensor_reliance.json 과 summary.md 를 out_dir 에 쓰고, md 문자열을 돌려준다."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "meta": meta,
        "availability": acc.availability(),
        "encoder_calls": acc.encoder_calls(),
        "conditions": acc.condition_table(),
        "derived": acc.derived(),
    }
    payload = _to_jsonable(result)
    # NaN/inf 가 남지 않았는지 검증(allow_nan=False 로 재직렬화되면 통과).
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    (out_dir / "probe_sensor_reliance.json").write_text(text, encoding="utf-8")

    md = build_summary_md(meta, acc)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return md


# ===========================================================================
# 체크포인트 md5
# ===========================================================================
def _md5(path):
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


# ===========================================================================
# main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", required=True, help="평가 config (val.py 와 동일)")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--max-imgs", type=int, default=200, dest="max_imgs")
    ap.add_argument("--rmm-ratio", type=float, default=0.5, dest="rmm_ratio")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-root", default=None, dest="dataset_root")
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    # torch 가 CUDA 를 쓰기 전에 가시 장치를 고정한다.
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', args.gpu)  # 이미 지정된 GPU 는 덮어쓰지 않는다
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

    import yaml
    import val as valmod

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    ds_cfg = cfg["DATASET"]
    if args.dataset_root:
        ds_cfg["ROOT"] = args.dataset_root
    if isinstance(ds_cfg.get("PHYSAUG"), dict):
        ds_cfg["PHYSAUG"]["ENABLE"] = False

    device = torch.device(cfg.get("DEVICE", "cpu"))
    valmod.setup_cudnn()

    isz = (cfg.get("TEST", {}).get("IMAGE_SIZE", cfg["EVAL"]["IMAGE_SIZE"])
           if args.split == "test" else cfg["EVAL"]["IMAGE_SIZE"])
    transform = valmod.get_val_augmentation(isz, dataset_cfg=ds_cfg)
    dataset, has_gt = valmod.create_dataset(ds_cfg, args.split, transform, args.split,
                                            macvi=False, eval_day=False)

    model = valmod.load_model(cfg, Path(args.model_path), device)
    model.eval()
    core = model.module if hasattr(model, "module") else model

    modal_names = list(ds_cfg["MODALS"])
    M = len(modal_names)
    modal_indices = tuple(getattr(getattr(core, "hires", None), "modal_indices",
                                  tuple(range(M))))

    # 데이터셋 전체에서 고르게 뽑는다.
    n = len(dataset)
    picked = np.unique(
        np.round(np.linspace(0, n - 1, args.max_imgs)).astype(int)).tolist()

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    sga = getattr(getattr(core, "encoder", None), "sga", None)
    sga_apply_indices = tuple(getattr(sga, "apply_indices", ()))
    acc = Accumulator(modal_names, modal_indices, sga_apply_indices)

    for k, idx in enumerate(picked):
        sample = dataset[idx]
        images = sample[0]
        base = [im.unsqueeze(0).to(device) for im in images]
        per_image = probe_one(model, core, base, modal_names, args.rmm_ratio, generator)
        acc.add(per_image)
        if (k + 1) % 20 == 0 or k == 0:
            print(f"[probe] {k + 1}/{len(picked)} (dataset idx {idx})", flush=True)

    meta = {
        "cfg": str(args.cfg),
        "model_path": str(args.model_path),
        "ckpt_md5": _md5(args.model_path),
        "split": args.split,
        "has_gt": bool(has_gt),
        "n_images": acc.n_images,
        "picked_indices": picked,
        "modal_names": modal_names,
        "modal_indices": list(modal_indices),
        "sga_apply_modals": acc.sga_apply_modals,
        "sga_offset_head": getattr(sga, "offset_head", None),
        "rmm_ratio": args.rmm_ratio,
        "seed": args.seed,
        "availability": acc.availability(),
        "encoder_calls": acc.encoder_calls(),
    }
    md = write_outputs(args.out, meta, acc)
    print(md)
    print(f"\n[probe] -> {Path(args.out)}")


if __name__ == "__main__":
    main()
