"""Phase 0: evaluate a LATUPNet checkpoint on BraTS in native space with BraTS metric conventions.

Writes one CSV row per case (appended as it goes, so a Kaggle timeout keeps partial results and a
rerun resumes) and a JSON summary comparing the legacy protocol (128^3 crop, empty cases dropped)
with the BraTS protocol (native 240x240x155, every case counted).

Example (Kaggle):
    python scripts/evaluate_brats.py --data-root /kaggle/input/brats20-dataset-training-validation \
        --split notebook-val --out-dir /kaggle/working/phase0
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.evaluation_metrics import compute_case_metrics, summarize  # noqa: E402
from modules.preprocessing.discovery import discover_brats_cases  # noqa: E402
from webapp.inference import (  # noqa: E402
    apply_crop_pad,
    build_brain_mask,
    inverse_crop_pad_resample,
    preprocess,
    region_probabilities_to_brats_labels,
    resample_to_shape,
)
from webapp.model import LATUPNet  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "outputs" / "best_latupnet_wavelet_region3_sigmoid_priority1.pth"
REGIONS = ("wt", "tc", "et")


def notebook_val_split(cases, seed=42, val_ratio=0.20):
    """Reproduce Cell 5 of the training notebook: shuffle discovered cases, first 20% are validation."""
    shuffled = list(cases)
    random.Random(seed).shuffle(shuffled)
    return shuffled[: max(1, int(len(shuffled) * val_ratio))]


def load_model(checkpoint, device):
    checkpoint = torch.load(checkpoint, map_location=device, weights_only=False)
    state = {key.removeprefix("module."): value for key, value in checkpoint["model_state_dict"].items()}
    model = LATUPNet(in_channels=9, num_classes=3, use_se=True, dropout_rate=0.2)
    model.load_state_dict(state, strict=True)
    config = checkpoint.get("config") or {}
    thresholds = tuple(float(config.get(f"{region}_threshold", 0.5)) for region in REGIONS)
    return model.to(device).eval(), thresholds


def evaluate_case(model, volumes, spacing, seg, thresholds, device):
    """Predict one case and score it in native space (BraTS) and inside the 128^3 crop (legacy)."""
    prepared = preprocess(volumes, spacing)
    tensor = torch.from_numpy(prepared.tensor).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(tensor).float())
        labels = region_probabilities_to_brats_labels(probabilities, thresholds)
    pred_model = labels.squeeze(0).cpu().numpy().astype(np.uint8)
    pred_model[~prepared.brain_mask] = 0

    pred_native = inverse_crop_pad_resample(pred_model, prepared.transform, order=0)
    pred_native[~build_brain_mask(volumes)] = 0

    seg = np.rint(seg).astype(np.int64)
    seg[~np.isin(seg, [0, 1, 2, 4])] = 0
    seg_crop = apply_crop_pad(resample_to_shape(seg, prepared.transform.resampled_shape, order=0), prepared.transform)
    seg_back = inverse_crop_pad_resample(seg_crop, prepared.transform, order=0)

    row = compute_case_metrics(pred_native, seg, spacing, compute_hd95=True)
    crop = compute_case_metrics(pred_model.astype(np.int64), seg_crop, (1.0, 1.0, 1.0), compute_hd95=True)
    row.update({f"crop_{key}": value for key, value in crop.items()})
    row["gt_tumor_voxels"] = int((seg > 0).sum())
    row["gt_tumor_voxels_outside_crop"] = int((seg > 0).sum() - (seg_back > 0).sum())
    return row


def legacy_mean(rows, metric, region):
    """Old metrics.py behaviour: inside the crop, drop cases where Dice was NaN / HD95 was inf."""
    gt_empty = np.array([row[f"crop_gt_empty_{region}"] for row in rows], dtype=bool)
    pred_empty = np.array([row[f"crop_pred_empty_{region}"] for row in rows], dtype=bool)
    values = np.array([row[f"crop_{metric}_{region}"] for row in rows], dtype=float)
    keep = ~(gt_empty & pred_empty) if metric == "dice" else ~(gt_empty | pred_empty)
    return float(values[keep].mean()) if keep.any() else float("nan"), int(keep.sum())


def summarize_rows(rows):
    summary = {"n_cases": len(rows), "brats_native": {}, "legacy_crop": {}, "empty_cases": {}}
    for region in REGIONS:
        for metric in ("dice", "hd95"):
            key = f"{metric}_{region}"
            summary["brats_native"][key] = summarize([row[key] for row in rows])
            mean, kept = legacy_mean(rows, metric, region)
            summary["legacy_crop"][key] = {"mean": mean, "n_kept": kept}
        gt_empty = sum(bool(row[f"gt_empty_{region}"]) for row in rows)
        pred_empty = sum(bool(row[f"pred_empty_{region}"]) for row in rows)
        mismatch = sum(bool(row[f"gt_empty_{region}"]) != bool(row[f"pred_empty_{region}"]) for row in rows)
        summary["empty_cases"][region] = {"gt_empty": gt_empty, "pred_empty": pred_empty, "one_side_empty": mismatch}
    outside = [row["gt_tumor_voxels_outside_crop"] for row in rows]
    summary["crop_loss"] = {"cases_with_tumor_outside_crop": int(sum(v > 0 for v in outside)), "max_voxels": int(max(outside))}
    return summary


def select_cases(args):
    cases = discover_brats_cases(Path(args.data_root))
    if not cases:
        raise SystemExit(f"No BraTS cases with *_seg.nii* found under {args.data_root}")
    print(f"Discovered {len(cases)} cases with segmentation")
    if args.folds_file:
        folds = json.loads(Path(args.folds_file).read_text())["folds"]
        wanted = set(folds[args.fold])
        cases = [case for case in cases if case["case_id"] in wanted]
    elif args.split == "notebook-val":
        cases = notebook_val_split(cases)
    return cases[: args.limit] if args.limit else cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--split", choices=("notebook-val", "all"), default="notebook-val")
    parser.add_argument("--folds-file", help="JSON from scripts/make_folds.py; overrides --split")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out-dir", default="phase0_eval")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N cases (smoke test)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_case.csv"
    cases = select_cases(args)
    model, thresholds = load_model(args.checkpoint, args.device)
    print(f"Evaluating {len(cases)} cases on {args.device}, thresholds {thresholds}")

    done = {}
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            done = {row["case_id"]: row for row in csv.DictReader(handle)}
    rows = []
    writer = None
    with csv_path.open("a", newline="") as handle:
        for index, case in enumerate(cases, 1):
            if case["case_id"] in done:
                rows.append(done[case["case_id"]])
                continue
            started = time.perf_counter()
            images = {name: nib.load(case[name]) for name in ("t1ce", "t2", "flair")}
            volumes = {name: image.get_fdata(dtype=np.float32) for name, image in images.items()}
            spacing = tuple(float(v) for v in images["t1ce"].header.get_zooms()[:3])
            seg = nib.load(case["seg"]).get_fdata(dtype=np.float32)
            row = {"case_id": case["case_id"], **evaluate_case(model, volumes, spacing, seg, thresholds, args.device)}
            row["seconds"] = round(time.perf_counter() - started, 2)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            print(f"[{index}/{len(cases)}] {case['case_id']} dice WT/TC/ET "
                  f"{row['dice_wt']:.3f}/{row['dice_tc']:.3f}/{row['dice_et']:.3f} ({row['seconds']}s)")

    rows = [{key: _parse(value) for key, value in row.items()} for row in rows]
    summary = summarize_rows(rows)
    summary.update({"checkpoint": str(args.checkpoint), "thresholds": thresholds, "split": args.split,
                    "folds_file": args.folds_file, "fold": args.fold if args.folds_file else None})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _parse(value):
    """CSV round-trip: resumed rows come back as strings."""
    if isinstance(value, str):
        if value in ("True", "False"):
            return value == "True"
        try:
            return float(value)
        except ValueError:
            return value
    return value


if __name__ == "__main__":
    main()
