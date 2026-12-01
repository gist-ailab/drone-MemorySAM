#!/usr/bin/env python3
"""DELIVER 체크포인트 앙상블과 센서 뷰 합의를 native GT에서 평가한다.

missing_modality_eval.py의 로더, zero-fill, 혼동행렬, IoU 규약을 재사용한다.
단일 예측도 합의와 동일하게 native 크기로 복원한 로짓의 확률로 채점한다.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.missing_modality_eval import (  # noqa: E402
    _case_miou, _present_names, common, missing_of, zero_fill,
)


def parse_views(specs, modal_names):
    """뷰 이름 -> 설정 순서의 남긴 센서 이름 튜플. loo는 loo-<제거 센서>로 확장."""
    modal_names = tuple(modal_names)
    if not modal_names or len(set(modal_names)) != len(modal_names):
        raise ValueError("DATASET.MODALS는 중복 없는 비어 있지 않은 목록이어야 합니다")
    views = {}
    for spec in specs:
        if spec == "full":
            additions = [("full", modal_names)]
        elif spec == "loo":
            additions = [
                (f"loo-{modal_names[i]}",
                 tuple(_present_names(tuple(j for j in range(len(modal_names)) if j != i),
                                      modal_names).split("+")))
                for i in range(len(modal_names))
            ]
        else:
            parts = spec.split("+")
            if any(part not in modal_names for part in parts):
                raise ValueError(f"알 수 없는 센서가 있는 뷰: {spec!r}")
            if len(set(parts)) != len(parts):
                raise ValueError(f"중복 센서가 있는 뷰: {spec!r}")
            present = tuple(i for i, name in enumerate(modal_names) if name in parts)
            retained = tuple(_present_names(present, modal_names).split("+"))
            additions = [(spec, retained)]
        for name, retained in additions:
            if not retained or any(not sensor for sensor in retained):
                raise ValueError(f"남긴 센서가 없는 뷰: {name!r}")
            if name in views:
                raise ValueError(f"중복 뷰: {name!r}")
            views[name] = retained
    if not views:
        raise ValueError("최소 한 개의 뷰가 필요합니다")
    return views


def parse_consensus(specs, view_names, loo_names):
    """합의 이름 -> 확장된 뷰 이름 목록. loo는 요청된 경우에만 허용."""
    available = set(view_names)
    loo_names = list(loo_names)
    result = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"합의는 이름=뷰1,뷰2 형식이어야 합니다: {spec!r}")
        name, members = spec.split("=", 1)
        if not name or "/" in name or name in result:
            raise ValueError(f"비어 있거나 중복되거나 '/'가 든 합의 이름: {name!r}")
        tokens = members.split(",")
        expanded = []
        for token in tokens:
            if token == "loo" and loo_names:
                expanded.extend(loo_names)
            elif token in available:
                expanded.append(token)
            else:
                raise ValueError(f"--views에 없는 뷰: {token!r}")
        if not expanded or len(set(expanded)) != len(expanded):
            raise ValueError(f"비어 있거나 중복된 합의 뷰: {spec!r}")
        result[name] = expanded
    return result


def mean_probs(list_of_logits_at_gt_size):
    """GT 크기 로짓 각각의 float32 softmax를 동일 가중치로 평균."""
    if not list_of_logits_at_gt_size:
        raise ValueError("평균할 로짓이 없습니다")
    total = None
    shape = list_of_logits_at_gt_size[0].shape
    for logits in list_of_logits_at_gt_size:
        if logits.shape != shape:
            raise ValueError("로짓 크기가 서로 다릅니다")
        prob = logits.float().softmax(dim=1)
        total = prob if total is None else total + prob
    return total / len(list_of_logits_at_gt_size)


def selftest():
    modals = ["img", "depth", "event", "lidar"]
    views = parse_views(["full", "loo"], modals)
    loo_names = [name for name in views if name.startswith("loo-")]
    assert len(loo_names) == len(modals)
    assert all(len(views[name]) == len(modals) - 1 and
               set(modals) - set(views[name]) == {name.removeprefix("loo-")}
               for name in loo_names)
    assert parse_consensus(["all=full,loo"], views, loo_names)["all"] == ["full"] + loo_names
    for fn, args in (
        (parse_views, (["img+unknown"], modals)),
        (parse_consensus, (["bad=missing"], views, loo_names)),
    ):
        try:
            fn(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("잘못된 센서/뷰를 허용했습니다")
    strong = torch.tensor([[[[5.0]], [[0.0]]]])
    weak_opposite = torch.tensor([[[[0.0]], [[1.0]]]])
    assert mean_probs([strong, strong]).argmax(dim=1).item() == strong.argmax(dim=1).item()
    assert mean_probs([strong, weak_opposite]).argmax(dim=1).item() == 0
    print("SELFTEST_OK")


def _md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _logits_at_gt(logits, orig_h, orig_w):
    """legal v2(tools/legal_rescore_v2.py)의 패딩 경계와 nearest-exact 복원을 채널별 float 로짓에 적용.

    로짓을 nearest-exact 로 올린 뒤 argmax 한 값은 argmax 뒤 nearest-exact 로 올린 값과 같으므로
    single/<model>/full 은 legal v2 수치를 그대로 재현해야 한다(실행 시 대조)."""
    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[-2] != logits.shape[-1]:
        raise ValueError("예상 로짓 크기: (1,C,S,S)")
    t = logits.shape[-1]
    if orig_w >= orig_h:
        scale = t / orig_w
        n_h, n_w = round(orig_h * scale), t
        pad_top = (t - n_h) // 2
        content = logits[:, :, pad_top:pad_top + n_h, :n_w]
    else:
        scale = t / orig_h
        n_h, n_w = t, round(orig_w * scale)
        pad_left = (t - n_w) // 2
        content = logits[:, :, :n_h, pad_left:pad_left + n_w]
    if content.shape[-2:] != (orig_h, orig_w):
        content = F.interpolate(content.float(), size=(orig_h, orig_w), mode="nearest-exact")  # legal v2 와 같은 중심 정렬
    return content.float()


def _case_names(model_names, view_names, consensus):
    names = [f"single/{model}/{view}" for model in model_names for view in view_names]
    if len(model_names) >= 2:
        names += [f"ens/{view}" for view in view_names]
    names += [f"cons/{model}/{name}" for model in model_names for name in consensus]
    if len(model_names) >= 2:
        names += [f"enscons/{name}" for name in consensus]
    return names


def _score_case(hist, probs, gt, n_classes, ignore, argmax_fn):
    pred = argmax_fn(probs, n_classes, None)[0].cpu().numpy().astype(np.int64)
    hist += common.confusion_matrix(pred, gt, n_classes, ignore)


def evaluate(models, loader, views, consensus, modal_names, n_classes, ignore,
             device, limit, argmax_fn):
    model_names = list(models)
    hists = {name: np.zeros((n_classes, n_classes), dtype=np.int64)
             for name in _case_names(model_names, views, consensus)}
    n_seen = 0
    with torch.no_grad():
        for images, labels, metas in tqdm(loader, desc="ensemble-view"):
            # 한 이미지의 모든 확률을 누적·채점하고 버린다. --batch는 로더 묶음 크기다.
            for b, meta in enumerate(metas):
                if limit and n_seen >= limit:
                    return hists, n_seen
                gt = meta.get("orig_label")
                if gt is None:
                    raise ValueError("DELIVER native GT(orig_label)가 없습니다")
                gt = gt.cpu().numpy().astype(np.int64)
                base = [x[b:b + 1].to(device) for x in images]
                probs = {}
                for model_name, model in models.items():
                    for view_name, retained in views.items():
                        present = tuple(i for i, name in enumerate(modal_names) if name in retained)
                        injected = zero_fill(base, missing_of(present, len(modal_names)))
                        # missing_modality_eval.evaluate와 동일하게 no_grad만 사용한다.
                        # config AMP=true여도 참조 경로는 autocast를 켜지 않는다.
                        output = model(injected, multimask_output=True)
                        logits = output[0] if isinstance(output, (tuple, list)) else output
                        logits = _logits_at_gt(logits, meta["orig_h"], meta["orig_w"])
                        prob = mean_probs([logits])
                        probs[model_name, view_name] = prob
                        _score_case(hists[f"single/{model_name}/{view_name}"], prob, gt,
                                    n_classes, ignore, argmax_fn)
                if len(models) >= 2:
                    for view_name in views:
                        avg = sum(probs[m, view_name] for m in model_names) / len(model_names)
                        _score_case(hists[f"ens/{view_name}"], avg, gt,
                                    n_classes, ignore, argmax_fn)
                for model_name in model_names:
                    for name, members in consensus.items():
                        avg = sum(probs[model_name, v] for v in members) / len(members)
                        _score_case(hists[f"cons/{model_name}/{name}"], avg, gt,
                                    n_classes, ignore, argmax_fn)
                if len(models) >= 2:
                    for name, members in consensus.items():
                        avg = sum(probs[m, v] for m in model_names for v in members)
                        avg = avg / (len(model_names) * len(members))
                        _score_case(hists[f"enscons/{name}"], avg, gt,
                                    n_classes, ignore, argmax_fn)
                n_seen += 1
                del probs
    return hists, n_seen


def _write_outputs(base, args, models, views, consensus, hists, n_images, class_names, selected_idx):
    base.mkdir(parents=True, exist_ok=True)
    if selected_idx is not None:
        (base / "selected_idx.txt").write_text(
            "".join(f"{i}\n" for i in selected_idx), encoding="utf-8")
    scores = {}
    with (base / "cases.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "mIoU", *class_names])
        for case, hist in hists.items():
            miou, ious = _case_miou(hist)
            scores[case] = round(miou, 2)
            writer.writerow([case, f"{miou:.2f}", *(f"{v:.2f}" for v in ious)])
            print(f"{case}: {miou:.2f}")
    np.savez_compressed(base / "hists.npz", **hists)
    summary = {
        "cfg": str(args.cfg), "split": args.split, "n_images": n_images,
        "limit": args.limit, "subset_num": args.subset_num, "batch": args.batch,
        "models": [{"name": name, "path": str(path), "md5": _md5(path)}
                   for name, path in zip(models, args.model_paths)],
        "views": {name: list(retained) for name, retained in views.items()},
        "consensus": consensus, "cases": scores,
        "tool_md5": _md5(Path(__file__).resolve()),
    }
    (base / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--cfg")
    parser.add_argument("--model_paths", nargs="+")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--split", choices=["val", "test", "train"], default="test")
    parser.add_argument("--out")
    parser.add_argument("--views", nargs="+", default=["full"])
    parser.add_argument("--consensus", nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--subset_num", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.cfg or not args.model_paths or not args.out:
        parser.error("--cfg, --model_paths, --out이 필요합니다")
    if args.batch < 1 or args.limit < 0 or args.subset_num < 0:
        parser.error("--batch는 1 이상, --limit/--subset_num은 0 이상이어야 합니다")
    names = args.names or [f"model{i + 1}" for i in range(len(args.model_paths))]
    if len(names) != len(args.model_paths) or len(set(names)) != len(names) or any(
        not name or "/" in name for name in names
    ):
        parser.error("--names는 체크포인트별 고유한 '/' 없는 이름이어야 합니다")

    import val as valmod

    with open(args.cfg) as file:
        cfg = yaml.load(file, Loader=yaml.SafeLoader)
    if str(cfg["DATASET"].get("NAME", "")).upper() != "DELIVER":
        parser.error("DELIVER 평가 config가 필요합니다")
    device = torch.device(cfg.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    valmod.setup_cudnn()
    dataset_cfg = cfg["DATASET"]
    eval_cfg = cfg["EVAL"]
    test_cfg = cfg.get("TEST", {})
    mode = args.split
    image_size = (eval_cfg["IMAGE_SIZE"] if mode in ("val", "train")
                  else test_cfg.get("IMAGE_SIZE", eval_cfg["IMAGE_SIZE"]))
    transform = valmod.get_val_augmentation(image_size, dataset_cfg=dataset_cfg)
    dataset, has_gt = valmod.create_dataset(dataset_cfg, mode, transform, mode,
                                            macvi=False, eval_day=False)
    if not has_gt:
        raise ValueError(f"{mode} 분할에는 GT가 없습니다")
    base_dataset = dataset
    selected_idx = None
    if args.subset_num:
        selected_idx = np.unique(np.linspace(0, len(dataset) - 1, args.subset_num).round().astype(int))
        dataset = Subset(dataset, selected_idx.tolist())
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=4,
                        pin_memory=False, collate_fn=valmod._collate_fn)
    models = {}
    for name, path in zip(names, args.model_paths):
        model = valmod.load_model(cfg, Path(path), device)
        model.eval()
        models[name] = model

    modal_names = list(dataset_cfg["MODALS"])
    views = parse_views(args.views, modal_names)
    loo_names = [name for name in views if name.startswith("loo-")]
    consensus = parse_consensus(args.consensus, views, loo_names)
    hists, n_images = evaluate(models, loader, views, consensus, modal_names,
                               base_dataset.n_classes, base_dataset.ignore_label,
                               device, args.limit, valmod._argmax_pred)
    _write_outputs(Path(args.out) / mode, args, models, views, consensus, hists,
                   n_images, list(common.CLASSES), selected_idx)


if __name__ == "__main__":
    main()
