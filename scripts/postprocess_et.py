"""ET post-processing (config E): relabel a case's ET as TC when it predicts fewer than T ET voxels.

T is chosen on a random subset of the fold's TRAINING cases (never the held-out fold), then applied to the
held-out fold next to T = 0 (no post-processing) and the literature value T = 500 (Huang 2021). The held-out
sweep is written too, as a sensitivity analysis only.

Only ET changes, so one inference pass per case is enough: a relabelled case gets an empty ET, scored with
the BraTS convention (Dice 1 / HD95 0 if the GT has no ET, else Dice 0 / HD95 373.13 mm).

Caveat: the model has seen its training cases, so it may predict fewer false ET there than on unseen cases;
with 5 folds, tune T on out-of-fold predictions instead.

Kaggle example:
    python scripts/postprocess_et.py --data-root "$TRAIN" --folds-file splits/brats2020_5fold.json --fold 0 \
        --cache-dir /tmp/brats_cache --out-dir /kaggle/working/et_B_f0 --checkpoint /kaggle/input/.../B_f0/last.pt
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.evaluation_metrics import HD95_EMPTY_PENALTY, summarize  # noqa: E402
from modules.preprocessing import PreprocessingConfig  # noqa: E402
from scripts.eval_mesh import load_checkpoint  # noqa: E402
from scripts.train import build_cache, evaluate, split_cases  # noqa: E402

DEFAULT_THRESHOLDS = (0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000)
LITERATURE_THRESHOLD = 500


def apply_threshold(row, threshold):
    """The row after relabel_small_et(labels, threshold): identical except ET when 0 < predicted ET < threshold."""
    row = dict(row)
    if 0 < row["pred_voxels_et"] < threshold:
        row["dice_et"] = 1.0 if row["gt_empty_et"] else 0.0
        row["hd95_et"] = 0.0 if row["gt_empty_et"] else HD95_EMPTY_PENALTY
        row["pred_empty_et"] = True
    return row


def score(rows, threshold):
    """Mean ET metrics after post-processing, and what it fixed and broke."""
    after = [apply_threshold(r, threshold) for r in rows]
    changed = [(r, a) for r, a in zip(rows, after) if a["pred_empty_et"] and not r["pred_empty_et"]]
    return {
        "threshold": threshold,
        "dice_et": summarize([a["dice_et"] for a in after]),
        "hd95_et": summarize([a["hd95_et"] for a in after]),
        "relabelled": len(changed),
        "fixed_false_et": sum(r["gt_empty_et"] for r, _ in changed),      # GT has no ET: Dice 0 -> 1
        "removed_true_et": sum(not r["gt_empty_et"] for r, _ in changed),  # GT has ET: lost
        "false_et_left": sum(a["gt_empty_et"] and not a["pred_empty_et"] for a in after),
    }


def choose_threshold(sweep):
    """Highest mean ET Dice on the tuning cases; ties go to the smallest threshold (least intervention)."""
    best = max(entry["dice_et"]["mean"] for entry in sweep)
    return min(entry["threshold"] for entry in sweep if np.isclose(entry["dice_et"]["mean"], best))


def write_rows(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--folds-file", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tune-cases", type=int, default=100, help="random training cases used to choose T (0 = all)")
    parser.add_argument("--thresholds", type=int, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--limit-cases", type=int, default=0, help="smoke test: first N held-out cases")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    run = SimpleNamespace(**vars(args), patch_size=tuple(PreprocessingConfig().patch_size),
                          amp=device.type == "cuda" and not args.no_amp)
    train_cases, held_out = split_cases(SimpleNamespace(**{**vars(args), "limit_cases": 0}))
    tune = random.Random(args.seed).sample(train_cases, min(args.tune_cases or len(train_cases), len(train_cases)))
    if args.limit_cases:
        held_out, tune = held_out[: args.limit_cases], tune[: args.limit_cases]
    thresholds = sorted(set(args.thresholds) | {0, LITERATURE_THRESHOLD})
    build_cache(tune + held_out, args.cache_dir, args.workers)
    model, _ = load_checkpoint(args.checkpoint, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"tuning on {len(tune)} training cases", flush=True)
    tune_rows = evaluate(model, tune, run, device, native=True)
    write_rows(out_dir / "tune_per_case.csv", tune_rows)
    print(f"held-out fold {args.fold}: {len(held_out)} cases", flush=True)
    held_rows = evaluate(model, held_out, run, device, native=True)
    write_rows(out_dir / "heldout_per_case.csv", held_rows)

    tune_sweep = [score(tune_rows, t) for t in thresholds]
    chosen = choose_threshold(tune_sweep)
    result = {
        "checkpoint": args.checkpoint, "fold": args.fold, "n_tune": len(tune_rows), "n_heldout": len(held_rows),
        "chosen_threshold": chosen,
        "heldout": {name: score(held_rows, t) for name, t in
                    (("none", 0), ("tuned", chosen), ("literature_500", LITERATURE_THRESHOLD))},
        "tune_sweep": tune_sweep,
        "heldout_sweep_sensitivity_only": [score(held_rows, t) for t in thresholds],
    }
    (out_dir / "summary_et.json").write_text(json.dumps(result, indent=2))
    for name, entry in result["heldout"].items():
        print(f"{name:15s} T={entry['threshold']:5d}  ET Dice {entry['dice_et']['mean']:.4f}  "
              f"HD95 {entry['hd95_et']['mean']:.2f}  fixed {entry['fixed_false_et']}  removed {entry['removed_true_et']}")


if __name__ == "__main__":
    main()
