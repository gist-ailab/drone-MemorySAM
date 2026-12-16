#!/usr/bin/env python3
"""tools/smoke_probe_sensor_reliance.py — probe_sensor_reliance 의 스모크.

실제 모델·데이터 없이 가짜 모듈로 probe_one 과 누적·파생 계산을 검증한다. 가짜
인코더는 입력에만 의존하거나(누출 0) 다른 센서를 섞도록(누출>0) 만들어, 무게 비·
누출 행렬·센서별 안내·측정 불가 처리·JSON 직렬화·hook 제거를 확인하고 마지막에
ALL PASS 를 찍는다.

실행:
  PYTHONPATH=semseg/models/sam2:. python tools/smoke_probe_sensor_reliance.py
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import tools.probe_sensor_reliance as P  # noqa: E402


# ===========================================================================
# 가짜 모듈
# ===========================================================================
class _Stash:
    """SGA stash 를 흉내 내는 단순 객체(두 평가용 속성만 가진다)."""

    def __init__(self):
        self._last_sel = None
        self._last_offset_absmean = None


class _GuidanceStash(_Stash):
    """센서 공유·센서별·손상 반응 안내 stash 를 흉내 낸다."""

    def __init__(self, M, mode):
        super().__init__()
        self.apply_indices = tuple(range(M))
        self.offset_head = "shared" if mode == "shared" else "per_sensor"
        self.stash_guidance = False
        self._last_om = None
        self.mode = mode


class OwnInputEncoder(nn.Module):
    """forward(x, modality_idx) 가 x 에만 의존한다(누출 0 을 만든다)."""

    def __init__(self):
        super().__init__()
        self.sga = _Stash()

    def forward(self, x, modality_idx):
        return x * 2.0


class NoSgaEncoder(OwnInputEncoder):
    """SGA 가 없는 인코더."""

    def __init__(self):
        super().__init__()
        del self.sga


class MixingEncoder(nn.Module):
    """다른 센서의 입력을 섞는다(누출>0 을 만든다). 모델이 매 forward 에 _all 을 채운다."""

    def __init__(self):
        super().__init__()
        self.sga = _Stash()
        self._all = None

    def forward(self, x, modality_idx):
        others = sum(t.mean() for k, t in enumerate(self._all) if k != modality_idx)
        return x * 2.0 + 0.1 * others


class _Hires:
    def __init__(self, modal_indices):
        self.modal_indices = tuple(modal_indices)
        self._last_stem_sel = None
        self._last_tap_attn = None


class FakeModel:
    """가짜 ReliaDINO. forward(inputs, multimask_output=True) 가 센서마다 encoder 를
    부르고, stash 를 '센서별 입력 절댓값 평균에 비례한 무게(센서 축 합 1)'로 채운다.

    옵션:
      fill_stash=False → 모든 stash 를 None 으로 둔다(측정 '해당 없음' 검증).
      double_calls=True → encoder 를 센서마다 두 번 불러 호출 수를 2M 으로 만든다
                          (누출 '측정 불가' 검증).
    """

    def __init__(self, M, encoder, fill_stash=True, double_calls=False):
        self.M = M
        self.encoder = encoder
        self.hires = _Hires(tuple(range(M)))
        self.fill_stash = fill_stash
        self.double_calls = double_calls

    def __call__(self, inputs, multimask_output=True):
        if isinstance(self.encoder, MixingEncoder):
            self.encoder._all = inputs
        feats = []
        for j in range(self.M):
            feats.append(self.encoder(inputs[j], j))
            if self.double_calls:
                feats.append(self.encoder(inputs[j], j))

        a = torch.stack([x.abs().mean() for x in inputs])        # (M,)
        s = float(a.sum())
        w = (a / a.sum()) if s > 0 else torch.full((self.M,), 1.0 / self.M)
        w4 = w.view(1, self.M, 1, 1).expand(1, self.M, 2, 2).contiguous()

        if self.fill_stash:
            self.hires._last_stem_sel = [w4.clone() for _ in range(4)]
            self.hires._last_tap_attn = w.view(1, 1, self.M).expand(5, 1, self.M).contiguous()
            if hasattr(self.encoder, "sga"):
                self.encoder.sga._last_sel = [w4.clone() for _ in range(3)]
                self.encoder.sga._last_offset_absmean = [float(s), float(s) * 0.5, None, float(s) * 2.0]
        else:
            self.hires._last_stem_sel = None
            self.hires._last_tap_attn = None
            if hasattr(self.encoder, "sga"):
                self.encoder.sga._last_sel = None
                self.encoder.sga._last_offset_absmean = None
        sga = getattr(self.encoder, "sga", None)
        if isinstance(sga, _GuidanceStash):
            sga._last_om = None
            if sga.stash_guidance:
                changed = bool(torch.count_nonzero(inputs[0]) == 0)
                sga._last_om = {}
                for sensor in sga.apply_indices:
                    for k in range(4):
                        off = (1.0 if sga.mode in ("shared", "responsive", "incomplete")
                               else float(sensor + 1))
                        if sga.mode == "responsive" and changed and sensor == 1:
                            off += 1.0
                        om = torch.empty(1, 27, 2, 2)
                        om[:, :18] = off
                        om[:, 18:] = (0.5 if sga.mode == "responsive" and changed
                                      and sensor == 1 else 0.0)
                        sga._last_om[sensor, k] = om
                if sga.mode == "incomplete":
                    del sga._last_om[sga.apply_indices[-1], 3]
        return (feats, None)


# ===========================================================================
# 유틸
# ===========================================================================
def make_inputs(M, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(1, 3, 4, 4, generator=g) + 0.1 for _ in range(M)]


def run_probe(model, core, modal_names, n_imgs=3, rmm_ratio=0.5, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sga = getattr(core.encoder, "sga", None)
    acc = P.Accumulator(modal_names, core.hires.modal_indices,
                        getattr(sga, "apply_indices", ()))
    last = None
    for k in range(n_imgs):
        base = make_inputs(len(modal_names), seed + 100 + k)
        last = P.probe_one(model, core, base, modal_names, rmm_ratio, gen)
        acc.add(last)
    return acc, last


def check(label, cond):
    status = "ok" if cond else "FAIL"
    print(f"[{status}] {label}")
    if not cond:
        raise AssertionError(label)


def smoke_meta(acc, modal_names, sga=None):
    return {
        "cfg": "smoke.yaml", "model_path": "smoke.pth", "ckpt_md5": "0" * 32,
        "split": "val", "has_gt": True, "n_images": acc.n_images,
        "picked_indices": list(range(acc.n_images)), "modal_names": modal_names,
        "modal_indices": list(acc.modal_indices),
        "sga_apply_modals": acc.sga_apply_modals,
        "sga_offset_head": getattr(sga, "offset_head", None),
        "rmm_ratio": 0.5, "seed": 0,
        "availability": acc.availability(), "encoder_calls": acc.encoder_calls(),
    }


# ===========================================================================
# 테스트
# ===========================================================================
def main():
    M = 3
    modal_names = ["rgb", "event", "lidar"]

    # --- 1·2: 입력에만 의존하는 인코더 + stash 채움 ------------------------
    enc = OwnInputEncoder()
    model = FakeModel(M, enc, fill_stash=True)
    core = model
    acc, _ = run_probe(model, core, modal_names)

    derived = acc.derived()
    for measure in ("stem_sel", "tap_attn", "sga_sel"):
        wr = derived["weight_ratio"][measure]
        check(f"1. {measure} weight_ratio 존재", wr is not None)
        rz = wr["ratio_zero"]
        check(f"1. {measure} ratio_zero ≈ 0",
              all(v is not None and abs(v) < 1e-6 for v in rz))
        check(f"1. {measure} n_sensors_halved == M", wr["n_sensors_halved"] == M)

    lm = derived["leak"]["zero"]
    check("2. 누출(zero) 행렬 존재", lm is not None)
    offdiag_zero = [lm["matrix"][j][i] for j in range(M) for i in range(M) if i != j]
    check("2. 누출 i≠j 가 정확히 0",
          all(v == 0.0 for v in offdiag_zero))
    diag = [lm["matrix"][j][j] for j in range(M)]
    check("2. 누출 i=j(0 채움) 가 1 에 가까움",
          all(v is not None and abs(v - 1.0) < 1e-3 for v in diag))
    check("2. offdiag_mean == 0", lm["offdiag_mean"] == 0.0)

    # --- 7: hook 제거 확인 (방금 돌린 own-input 인코더) --------------------
    check("7. probe 뒤 encoder._forward_hooks 비어 있음",
          len(enc._forward_hooks) == 0)

    # --- 6: write_outputs JSON 이 NaN 없이 읽힘 ----------------------------
    meta = smoke_meta(acc, modal_names, enc.sga)
    with tempfile.TemporaryDirectory() as td:
        P.write_outputs(td, meta, acc)
        jpath = Path(td) / "probe_sensor_reliance.json"
        loaded = json.loads(jpath.read_text(encoding="utf-8"))
        json.dumps(loaded, allow_nan=False)      # NaN 있으면 여기서 ValueError
        check("6. JSON 이 json.load 로 읽히고 NaN 없음", True)
        check("6. summary.md 생성됨", (Path(td) / "summary.md").exists())

    # --- 3: 다른 센서를 섞는 인코더 → i≠j 누출 > 0 ------------------------
    enc2 = MixingEncoder()
    model2 = FakeModel(M, enc2, fill_stash=True)
    acc2, _ = run_probe(model2, model2, modal_names)
    lm2 = acc2.derived()["leak"]["zero"]
    check("3. 혼합 인코더 누출 행렬 존재", lm2 is not None)
    check("3. 혼합 인코더 i≠j 누출 평균 > 0",
          lm2["offdiag_mean"] is not None and lm2["offdiag_mean"] > 0.0)

    # --- 4: stash 전부 None → 죽지 않고 '해당 없음' -----------------------
    enc3 = OwnInputEncoder()
    model3 = FakeModel(M, enc3, fill_stash=False)
    acc3, _ = run_probe(model3, model3, modal_names)
    avail3 = acc3.availability()
    check("4. stash None 이면 stem_sel 측정 불가", avail3["stem_sel"] is False)
    check("4. stash None 이면 tap_attn 측정 불가", avail3["tap_attn"] is False)
    check("4. stash None 이면 sga_sel 측정 불가", avail3["sga_sel"] is False)
    d3 = acc3.derived()
    check("4. stash None 이면 weight_ratio None",
          all(d3["weight_ratio"][m] is None for m in ("stem_sel", "tap_attn", "sga_sel")))
    # 누출은 인코더가 살아 있으므로 여전히 측정된다(죽지 않음을 확인).
    check("4. stash None 이어도 누출은 측정됨", d3["leak"]["zero"] is not None)

    # --- 5: 인코더 호출 수가 2M → 누출 '측정 불가', 나머지는 계속 --------
    enc4 = OwnInputEncoder()
    model4 = FakeModel(M, enc4, fill_stash=True, double_calls=True)
    acc4, last4 = run_probe(model4, model4, modal_names)
    calls = acc4.encoder_calls()
    check("5. 인코더 호출 수가 2M 로 기록됨",
          all(calls[cid] == [2 * M] for cid in calls))
    d4 = acc4.derived()
    check("5. 호출 수 불일치면 누출 측정 불가(zero)", d4["leak"]["zero"] is None)
    check("5. 호출 수 불일치면 누출 측정 불가(rmm)", d4["leak"]["rmm"] is None)
    check("5. 누출 사유 문자열 기록됨",
          any("측정 불가" in (r or "") for r in last4["leak_reason"].values()))
    check("5. 호출 수 불일치여도 무게 측정은 계속됨",
          d4["weight_ratio"]["stem_sel"] is not None)

    # --- 8: 공유 안내는 퍼짐 0, 센서별 안내는 퍼짐 > 0 --------------------
    shared_enc = OwnInputEncoder()
    shared_enc.sga = _GuidanceStash(M, "shared")
    shared_model = FakeModel(M, shared_enc)
    shared_acc, shared_last = run_probe(shared_model, shared_model, modal_names)
    check("8. 공유 안내의 센서 간 퍼짐은 0",
          np.array_equal(shared_acc.mean("sga_guide_spread", "clean"), np.zeros(4)))
    check("8. 측정 뒤 stash_guidance 원래 값 복구",
          shared_enc.sga.stash_guidance is False)
    check("8. clean 안내 반응은 None",
          shared_last["sga_guide_resp_off"]["clean"] is None)

    distinct_enc = OwnInputEncoder()
    distinct_enc.sga = _GuidanceStash(M, "distinct")
    distinct_model = FakeModel(M, distinct_enc)
    distinct_acc, _ = run_probe(distinct_model, distinct_model, modal_names)
    check("8. 센서별 안내의 센서 간 퍼짐은 양수",
          np.all(distinct_acc.mean("sga_guide_spread", "clean") > 0))
    check("8. 센서 축·머리 종류 설정",
          distinct_acc.sga_apply_modals == modal_names and
          distinct_enc.sga.offset_head == "per_sensor")

    # --- 9: rgb 손상 시 event 안내만 바뀐다 ------------------------------
    response_enc = OwnInputEncoder()
    response_enc.sga = _GuidanceStash(M, "responsive")
    response_model = FakeModel(M, response_enc)
    response_acc, response_last = run_probe(response_model, response_model, modal_names)
    resp = response_acc.mean("sga_guide_resp_off", "zero_rgb")
    check("9. 손상 조건의 event 안내 반응만 양수",
          resp[1] > 0 and resp[0] == 0 and resp[2] == 0)
    mod_resp = response_acc.mean("sga_guide_resp_mod", "zero_rgb")
    check("9. 손상 조건의 event 변조 반응만 양수",
          mod_resp[1] > 0 and mod_resp[0] == 0 and mod_resp[2] == 0)
    check("9. 조건별 안내 통계 모양",
          response_last["sga_guide_off"]["clean"].shape == (M, 4) and
          response_last["sga_guide_mod"]["clean"].shape == (M, 4))
    with tempfile.TemporaryDirectory() as td:
        P.write_outputs(td, smoke_meta(response_acc, modal_names, response_enc.sga), response_acc)
        report = (Path(td) / "summary.md").read_text(encoding="utf-8")
        loaded = json.loads((Path(td) / "probe_sensor_reliance.json").read_text(encoding="utf-8"))
        check("9. 안내 표·반응 표가 보고서에 있음",
              "## 4. SGA 센서별 안내" in report and "## 5. 안내 반응" in report and
              "| rgb | event | lidar |" in report)
        check("9. JSON 안내값과 메타데이터 기록",
              loaded["meta"]["sga_apply_modals"] == modal_names and
              loaded["meta"]["sga_offset_head"] == "per_sensor" and
              loaded["conditions"]["zero_rgb"]["sga_guide_resp_off"][1] > 0)

    # --- 10: 옛 SGA·SGA 없음·불완전 stash 는 측정 불가 -------------------
    incomplete_enc = OwnInputEncoder()
    incomplete_enc.sga = _GuidanceStash(M, "incomplete")
    incomplete_model = FakeModel(M, incomplete_enc)
    incomplete_acc, _ = run_probe(incomplete_model, incomplete_model, modal_names)
    check("10. 불완전한 om stash 는 측정 불가",
          all(incomplete_acc.mean(m, "clean") is None for m in P.Accumulator._GUIDES))
    for label, old_model in (("옛 SGA", model),
                             ("SGA 없음", FakeModel(M, NoSgaEncoder()))):
        old_acc, old_last = run_probe(old_model, old_model, modal_names)
        check(f"10. {label} 새 측정 None",
              all(old_last[m]["clean"] is None and old_acc.mean(m, "clean") is None
                  for m in P.Accumulator._GUIDES))
        with tempfile.TemporaryDirectory() as td:
            P.write_outputs(td, smoke_meta(old_acc, modal_names,
                                           getattr(old_model.encoder, "sga", None)), old_acc)
            report = (Path(td) / "summary.md").read_text(encoding="utf-8")
            check(f"10. {label} 보고서에 해당 없음",
                  "## 4. SGA 센서별 안내 (정상 입력)\n\n### 오프셋 절댓값 평균\n\n해당 없음"
                  in report and "#### 오프셋 반응\n\n해당 없음" in report)

    print("\nALL PASS")


if __name__ == "__main__":
    main()
