"""Mesh-quality evaluation of trained checkpoints on the held-out fold (proposal H1).

For each case and region (WT, TC, ET) it builds the ground-truth mesh (marching cubes on the GT mask) and
compares against it:
    mask_mc         marching cubes on the predicted mask (current pipeline)
    mask_mc_taubin  the same mesh after Taubin smoothing
    sdf_mc          zero level of the predicted SDF (checkpoints with an SDF head)
plus one reference row per case, gt_taubin (smoothed GT mesh vs GT mesh): the error a perfectly smooth but
otherwise exact surface already gets against the staircase GT, so read sub-voxel differences against it.

Meshes are built in the cached brain-box space (1 mm isotropic, the training grid). Predicted labels and the
SDF are both cut to the brain mask, so neither method gets surfaces outside the brain.

Kaggle example (several checkpoints share one pass over the data):
    python scripts/eval_mesh.py --data-root "$TRAIN" --folds-file splits/brats2020_5fold.json --fold 0 \
        --cache-dir /tmp/brats_cache --out-dir /kaggle/working/mesh_f0 \
        --checkpoint B=/kaggle/input/phase1/B_f0/last.pt --checkpoint C=/kaggle/input/phase1/C_f0/last.pt
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.evaluation_metrics.mesh import mesh_from_volume, surface_metrics, taubin_smooth, topology_metrics  # noqa: E402
from modules.evaluation_metrics.metrics import region_masks_from_labels  # noqa: E402
from modules.model import LATUPNet  # noqa: E402
from modules.preprocessing import PreprocessingConfig  # noqa: E402
from modules.preprocessing.dataset import load_cached_case  # noqa: E402
from scripts.train import build_cache, predict_case, split_cases  # noqa: E402

REGIONS = ("WT", "TC", "ET")
PAIRED_METRICS = ("surface_dice_1mm", "surface_dice_2mm", "assd", "hd95_surface", "abs_volume_error", "dihedral_deg")


def load_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    config = state["config"]["model"]
    model = LATUPNet(num_classes=3, use_se=True, dropout_rate=0.2, **{"in_channels": 9, **config})  # pre-A checkpoints lack it
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval(), float(config.get("sdf_clip", 10.0))


def mesh_row(mesh, gt_mesh, gt_voxels, voxel_mm3, seconds):
    """Metrics of one mesh against the GT mesh; surface metrics are NaN when either side is empty."""
    vertices, faces = mesh
    row = {"extract_ms": round(seconds * 1000, 1), "pred_empty": len(faces) == 0}
    if len(faces):
        row.update(topology_metrics(vertices, faces))
    if len(faces) and len(gt_mesh[1]):
        row.update(surface_metrics(mesh, gt_mesh))
    if gt_voxels and len(faces):
        gt_volume = gt_voxels * voxel_mm3
        row["volume_error"] = (row["mesh_volume_mm3"] - gt_volume) / gt_volume
        row["abs_volume_error"] = abs(row["volume_error"])
    return row


def evaluate_case(case_id, models, args, device, spacing):
    _, mask, brain, _ = load_cached_case(case_id, args.cache_dir)
    brain = np.asarray(brain)
    gt_regions = region_masks_from_labels(np.asarray(mask).astype(np.int64))
    voxel_mm3 = float(np.prod(spacing))
    rows = []

    def add(model, region, method, mesh, gt_mesh, gt_voxels, seconds):
        rows.append({"case_id": case_id, "model": model, "region": region, "method": method,
                     "gt_voxels": gt_voxels, **mesh_row(mesh, gt_mesh, gt_voxels, voxel_mm3, seconds)})

    gt_meshes = {}
    for region in REGIONS:
        gt_mesh = gt_meshes[region] = mesh_from_volume(gt_regions[region], 0.5, spacing, outside=0.0)
        started = time.perf_counter()
        smoothed = (taubin_smooth(gt_mesh[0], gt_mesh[1], args.taubin_iters), gt_mesh[1])
        add("GT", region, "gt_taubin", smoothed, gt_mesh, int(gt_regions[region].sum()), time.perf_counter() - started)

    for name, (model, clip) in models.items():
        labels, _, _, sdf = predict_case(model, case_id, args, device)
        pred_regions = region_masks_from_labels(labels.astype(np.int64))
        for index, region in enumerate(REGIONS):
            gt_mesh, gt_voxels = gt_meshes[region], int(gt_regions[region].sum())
            started = time.perf_counter()
            mesh = mesh_from_volume(pred_regions[region], 0.5, spacing, outside=0.0)
            mc_seconds = time.perf_counter() - started
            add(name, region, "mask_mc", mesh, gt_mesh, gt_voxels, mc_seconds)
            started = time.perf_counter()
            smoothed = (taubin_smooth(mesh[0], mesh[1], args.taubin_iters), mesh[1])
            add(name, region, "mask_mc_taubin", smoothed, gt_mesh, gt_voxels, mc_seconds + time.perf_counter() - started)
            if sdf is not None:
                field = np.where(brain, sdf[index], clip)
                started = time.perf_counter()
                mesh = mesh_from_volume(field, 0.0, spacing, outside=clip)
                add(name, region, "sdf_mc", mesh, gt_mesh, gt_voxels, time.perf_counter() - started)
    return rows


def summarize(rows):
    """Per (model, region, method): mean and median of each metric over the cases where it is defined."""
    metrics = sorted({k for row in rows for k, v in row.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "gt_voxels"})
    groups = {}
    for row in rows:
        groups.setdefault((row["model"], row["region"], row["method"]), []).append(row)
    summary = {}
    for (model, region, method), group in groups.items():
        entry = {"n_cases": len(group), "pred_empty": sum(r["pred_empty"] for r in group),
                 "watertight_rate": float(np.mean([r["watertight"] for r in group if "watertight" in r] or [np.nan]))}
        for metric in metrics:
            values = np.array([r[metric] for r in group if metric in r], dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                entry[metric] = {"mean": float(values.mean()), "median": float(np.median(values)), "n": int(len(values))}
        summary[f"{model}/{region}/{method}"] = entry
    return summary


def paired_tests(rows):
    """Wilcoxon signed-rank of sdf_mc against mask_mc and mask_mc_taubin, same model, region and case (H1)."""
    index = {(r["model"], r["region"], r["method"], r["case_id"]): r for r in rows}
    tests = {}
    for model, region in sorted({(r["model"], r["region"]) for r in rows if r["method"] == "sdf_mc"}):
        for baseline in ("mask_mc", "mask_mc_taubin"):
            for metric in PAIRED_METRICS:
                pairs = [(index[(model, region, "sdf_mc", c)].get(metric), index[(model, region, baseline, c)].get(metric))
                         for (m, g, method, c) in index if (m, g, method) == (model, region, "sdf_mc")]
                pairs = np.array([p for p in pairs if None not in p and np.all(np.isfinite(p))], dtype=float)
                if len(pairs) < 2 or np.allclose(pairs[:, 0], pairs[:, 1]):
                    continue
                tests[f"{model}/{region}/sdf_mc-vs-{baseline}/{metric}"] = {
                    "mean_diff": float((pairs[:, 0] - pairs[:, 1]).mean()), "n": int(len(pairs)),
                    "p": float(wilcoxon(pairs[:, 0], pairs[:, 1]).pvalue)}
    return tests


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--folds-file", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH",
                        help="repeatable, e.g. --checkpoint C=/path/C_f0/last.pt")
    parser.add_argument("--taubin-iters", type=int, default=10)
    parser.add_argument("--overlap", type=float, default=0.5, help="sliding-window overlap (as in training)")
    parser.add_argument("--limit-cases", type=int, default=0, help="evaluate only the first N held-out cases")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    for item in args.checkpoint:
        if "=" not in item:
            parser.error(f"--checkpoint expects NAME=PATH, got {item!r}")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    config = PreprocessingConfig()
    run = SimpleNamespace(**vars(args), patch_size=tuple(config.patch_size),
                          amp=device.type == "cuda" and not args.no_amp)
    _, cases = split_cases(SimpleNamespace(**{**vars(args), "limit_cases": 0}))  # limit only the held-out list
    if args.limit_cases:
        cases = cases[: args.limit_cases]
    build_cache(cases, args.cache_dir, args.workers)
    models = {}
    for item in args.checkpoint:
        name, path = item.split("=", 1)
        models[name] = load_checkpoint(path, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, case in enumerate(cases, 1):
        started = time.perf_counter()
        with torch.no_grad():
            rows.extend(evaluate_case(case["case_id"], models, run, device, config.target_spacing))
        print(f"[{number}/{len(cases)}] {case['case_id']} ({time.perf_counter() - started:.1f}s)", flush=True)

    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out_dir / "per_case_mesh.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {"fold": args.fold, "n_cases": len(cases), "checkpoints": dict(i.split("=", 1) for i in args.checkpoint),
              "taubin_iters": args.taubin_iters, "space": "cached brain box, 1 mm isotropic",
              "summary": summarize(rows), "paired_tests": paired_tests(rows)}
    (out_dir / "summary_mesh.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["paired_tests"], indent=2))


if __name__ == "__main__":
    main()
