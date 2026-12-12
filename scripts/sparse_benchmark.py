"""Phase-2 sparse-slice benchmark (steps 2.1/2.2): how segmentation and meshes degrade when only every k-th
axial slice is acquired, for models that see the slices linearly interpolated back to 1 mm (baseline L1).

For every held-out case, k in --k and slice profile in --variants ("thin": the slice itself, "thick": the
mean of the k-mm slab), a per-case slice offset is drawn from the seed so every model sees the same slices.
The images are sparsified right after loading, so brain mask, normalisation and wavelets only see acquired
slices. Predictions are scored against the full 1 mm labels in native space: BraTS Dice/HD95, Dice by distance
to the nearest acquired slice (d0..d4, d4 = 4 or more), and mesh metrics against the GT mesh.

Kaggle example:
    python scripts/sparse_benchmark.py --data-root "$TRAIN" --folds-file splits/brats2020_5fold.json --fold 0 \
        --out-dir /kaggle/working/sparse_f0 --checkpoint A=/kaggle/input/.../A_f0/last.pt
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.evaluation_metrics import compute_case_metrics, logits_to_brats_labels  # noqa: E402
from modules.evaluation_metrics.mesh import mesh_from_volume  # noqa: E402
from modules.evaluation_metrics.metrics import region_masks_from_labels  # noqa: E402
from modules.preprocessing import PreprocessingConfig  # noqa: E402
from modules.preprocessing.pipeline import preprocess_case_bbox  # noqa: E402
from modules.preprocessing.sparse import distance_to_kept, kept_slices, model_input, sparse_slices  # noqa: E402
from scripts.eval_mesh import load_checkpoint, mesh_row  # noqa: E402
from scripts.train import THRESHOLDS, sliding_window_logits, split_cases, to_native  # noqa: E402

REGIONS = ("WT", "TC", "ET")
MESH_KEYS = ("surface_dice_1mm", "assd", "hd95_surface", "abs_volume_error")
DISTANCE_BINS = 5  # d0..d4, the last bin collects every distance >= 4


def slice_offset(seed, case_id, k):
    return random.Random(f"{seed}-{case_id}-{k}").randrange(k)


class _SparseJobs(Dataset):
    """Preprocesses one (case, k, variant) per item in DataLoader workers."""

    def __init__(self, jobs):
        self.jobs = jobs

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, index):
        case, k, variant, offset = self.jobs[index]
        image, _, brain, meta = preprocess_case_bbox(
            case, require_mask=False, transform=lambda a: sparse_slices(a, k, offset, thick=variant == "thick"))
        return index, image.astype(np.float16), brain, meta


def dice_by_distance(pred, target, distance):
    """Dice over the axial slices at each distance bin; NaN where the bin holds neither mask."""
    row = {}
    bins = np.minimum(distance, DISTANCE_BINS - 1)
    for b in range(DISTANCE_BINS):
        p, t = pred[:, :, bins == b], target[:, :, bins == b]
        total = p.sum() + t.sum()
        row[b] = float(2 * np.logical_and(p, t).sum() / total) if total else float("nan")
    return row


def score_case(labels, seg, spacing, kept, gt_meshes):
    row = compute_case_metrics(labels, seg, spacing, compute_hd95=True)
    row["pred_voxels_et"] = int((labels == 4).sum())
    distance = distance_to_kept(seg.shape[2], kept)
    voxel_mm3 = float(np.prod(spacing))
    pred_regions, gt_regions = region_masks_from_labels(labels), region_masks_from_labels(seg)
    for region in REGIONS:
        key = region.lower()
        for b, value in dice_by_distance(pred_regions[region], gt_regions[region], distance).items():
            row[f"dice_{key}_d{b}"] = value
        mesh = mesh_from_volume(pred_regions[region], 0.5, spacing, outside=0.0)
        metrics = mesh_row(mesh, gt_meshes[region], int(gt_regions[region].sum()), voxel_mm3, 0.0)
        row.update({f"{name}_{key}": metrics[name] for name in MESH_KEYS if name in metrics})
    return row


def summarize(rows):
    """Mean and median of every numeric metric per (model, k, variant), over the cases where it is defined."""
    groups = {}
    for row in rows:
        groups.setdefault(f"{row['model']}/k{row['k']}/{row['variant']}", []).append(row)
    metrics = [key for key in rows[0] if key.startswith(("dice_", "hd95_", *MESH_KEYS))]
    summary = {}
    for name, group in groups.items():
        entry = {"n_cases": len(group)}
        for metric in metrics:
            values = np.array([r.get(metric, np.nan) for r in group], dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                entry[metric] = {"mean": float(values.mean()), "median": float(np.median(values)), "n": int(len(values))}
        summary[name] = entry
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--folds-file", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH",
                        help="repeatable, e.g. --checkpoint A=/path/A_f0/last.pt")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 5, 8])
    parser.add_argument("--variants", nargs="+", choices=("thin", "thick"), default=["thin", "thick"])
    parser.add_argument("--limit-cases", type=int, default=0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if any("=" not in item for item in args.checkpoint):
        parser.error("--checkpoint expects NAME=PATH")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    patch_size = tuple(PreprocessingConfig().patch_size)
    _, cases = split_cases(argparse.Namespace(**{**vars(args), "limit_cases": 0}))
    if args.limit_cases:
        cases = cases[: args.limit_cases]
    models = {name: load_checkpoint(path, device)[0] for name, path in (c.split("=", 1) for c in args.checkpoint)}

    # k = 1 has no slab to average, so its thick variant would repeat thin
    jobs = [(case, k, variant, slice_offset(args.seed, case["case_id"], k))
            for case in cases for k in args.k for variant in args.variants if not (k == 1 and variant == "thick")]
    loader = DataLoader(_SparseJobs(jobs), batch_size=None, num_workers=args.workers)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, gt = [], {"case_id": None}
    # shortcut: rows are kept in memory and written at the end; add resume if a run outgrows one Kaggle session
    for index, image, brain, meta in loader:
        started = time.perf_counter()
        case, k, variant, offset = jobs[index]
        if gt["case_id"] != case["case_id"]:  # jobs are ordered by case: load the GT and its meshes once
            seg = np.rint(nib.load(case["seg"]).get_fdata(dtype=np.float32)).astype(np.int64)
            seg[~np.isin(seg, [0, 1, 2, 4])] = 0
            spacing = tuple(meta["spacing"])
            gt = {"case_id": case["case_id"], "seg": seg, "spacing": spacing,
                  "meshes": {r: mesh_from_volume(m, 0.5, spacing, outside=0.0)
                             for r, m in region_masks_from_labels(seg).items()}}
        kept = kept_slices(int(meta["resampled_shape"][2]), k, offset)
        if int(meta["resampled_shape"][2]) != gt["seg"].shape[2]:
            raise ValueError(f"{case['case_id']}: distance bins assume 1 mm axial spacing (true for BraTS)")
        image, brain = np.asarray(image, dtype=np.float32), np.asarray(brain)
        z_low, z_high = meta["bbox"][2]
        acquired = np.isin(np.arange(z_low, z_high), kept)  # slice mask for 4-channel (K0) models, in box space
        for name, model in models.items():
            with torch.no_grad():
                logits = sliding_window_logits(model, model_input(image, model.in_channels, acquired), patch_size,
                                               args.overlap, device, amp)
            labels = logits_to_brats_labels(logits[:3].unsqueeze(0), *THRESHOLDS)[0].cpu().numpy().astype(np.uint8)
            labels[~brain] = 0
            native = to_native(labels, meta).astype(np.int64)
            rows.append({"case_id": case["case_id"], "model": name, "k": k, "variant": variant, "offset": offset,
                         **score_case(native, gt["seg"], gt["spacing"], kept, gt["meshes"])})
        print(f"[{index + 1}/{len(jobs)}] {case['case_id']} k={k} {variant} ({time.perf_counter() - started:.1f}s)",
              flush=True)

    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out_dir / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {"fold": args.fold, "n_cases": len(cases), "k": args.k, "variants": args.variants, "seed": args.seed,
              "checkpoints": dict(c.split("=", 1) for c in args.checkpoint),
              "protocol": "axial slices kept every k from a seeded per-case offset, linear interpolation to 1 mm, "
                          "scored on full 1 mm labels in native space",
              "summary": summarize(rows)}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    for name, entry in result["summary"].items():
        print(name, " ".join(f"{m}={entry[m]['mean']:.3f}" for m in ("dice_wt", "dice_tc", "dice_et") if m in entry))


if __name__ == "__main__":
    main()
