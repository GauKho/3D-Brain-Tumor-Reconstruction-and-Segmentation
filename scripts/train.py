"""Train LATUPNet on one cross-validation fold: brain-bbox patches, sliding-window inference, BraTS metrics.

Pipeline (proposal, option b): every case is preprocessed once over its brain bounding box (no 128^3
centre crop) into --cache-dir; training draws random 128^3 patches (1/3 centred on tumor); validation
and the final evaluation run a sliding window over the whole box and paste the prediction back into
native 240x240x155 space before scoring with BraTS conventions.

Optimisation matches the original notebook: AdamW lr 1e-4, weight decay 1e-5, cosine to 1e-6,
batch 2, AMP, grad clip 1.0, region Dice with ET weight x1.1, seed 42.

The reported model is the last epoch: the held-out fold is the test set, so it is never used to pick a
checkpoint (validation Dice every --val-every epochs is logged for monitoring only).

Kaggle example (one session; resume later with --resume <out-dir>/last.pt):
    python scripts/train.py --data-root "$TRAIN" --folds-file folds.json --fold 0 \
        --cache-dir /tmp/brats_cache --out-dir /kaggle/working/train_B_f0 --epochs 100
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
from skimage.transform import resize
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.evaluation_metrics import compute_case_metrics, logits_to_brats_labels, summarize  # noqa: E402
from modules.model import LATUPNet, WeightedRegionDiceLoss  # noqa: E402
from modules.preprocessing import PreprocessingConfig, discover_brats_cases  # noqa: E402
from modules.preprocessing.dataset import BraTSPatchDataset, cache_case, load_cached_case  # noqa: E402

REGIONS = ("wt", "tc", "et")
THRESHOLDS = (0.5, 0.5, 0.5)


class _CacheJobs(Dataset):
    """Lets a DataLoader preprocess cases in parallel worker processes."""

    def __init__(self, cases, cache_dir):
        self.cases, self.cache_dir = cases, cache_dir

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        cache_case(self.cases[index], self.cache_dir, PreprocessingConfig())
        return self.cases[index]["case_id"]


def build_cache(cases, cache_dir, workers):
    started = time.perf_counter()
    loader = DataLoader(_CacheJobs(cases, cache_dir), batch_size=None, num_workers=workers)
    for done, _ in enumerate(loader, 1):
        if done % 25 == 0 or done == len(cases):
            print(f"cache {done}/{len(cases)} ({time.perf_counter() - started:.0f}s)", flush=True)


def window_starts(size, patch, step):
    starts = list(range(0, size - patch + 1, step))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


@torch.no_grad()
def sliding_window_logits(model, image, patch_size, overlap, device, amp):
    """Average logits of overlapping patches over a whole [C, D, H, W] volume (each axis >= patch)."""
    shape = image.shape[1:]
    steps = [max(1, int(p * (1 - overlap))) for p in patch_size]
    total = torch.zeros((3, *shape), device=device)
    count = torch.zeros(shape, device=device)
    volume = torch.from_numpy(np.asarray(image, dtype=np.float32))
    # shortcut: uniform averaging, not nnU-Net's Gaussian weighting; switch if patch borders show seams.
    for z in window_starts(shape[0], patch_size[0], steps[0]):
        for y in window_starts(shape[1], patch_size[1], steps[1]):
            for x in window_starts(shape[2], patch_size[2], steps[2]):
                region = (slice(z, z + patch_size[0]), slice(y, y + patch_size[1]), slice(x, x + patch_size[2]))
                batch = volume[(slice(None), *region)].unsqueeze(0).to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(batch)
                total[(slice(None), *region)] += logits[0].float()
                count[region] += 1
    return total / count


def to_native(labels, meta):
    """Paste brain-box labels back into native (original) voxel space."""
    full = np.zeros(meta["padded_shape"], dtype=np.uint8)
    full[tuple(slice(low, high) for low, high in meta["bbox"])] = labels
    full = full[tuple(slice(0, size) for size in meta["resampled_shape"])]
    if list(full.shape) != list(meta["original_shape"]):
        full = resize(full, meta["original_shape"], order=0, preserve_range=True, anti_aliasing=False)
    return full.astype(np.uint8)


def predict_case(model, case_id, args, device):
    image, mask, brain, meta = load_cached_case(case_id, args.cache_dir)
    logits = sliding_window_logits(model, image, args.patch_size, args.overlap, device, args.amp)
    labels = logits_to_brats_labels(logits.unsqueeze(0), *THRESHOLDS)[0].cpu().numpy().astype(np.uint8)
    labels[~np.asarray(brain)] = 0
    return labels, np.asarray(mask), meta


def evaluate(model, cases, args, device, native):
    """Dice in brain-box space (monitoring) or full BraTS metrics in native space (final)."""
    model.eval()
    rows = []
    for index, case in enumerate(cases, 1):
        started = time.perf_counter()
        labels, mask, meta = predict_case(model, case["case_id"], args, device)
        if native:
            seg = np.rint(nib.load(case["seg"]).get_fdata(dtype=np.float32)).astype(np.int64)
            seg[~np.isin(seg, [0, 1, 2, 4])] = 0
            row = compute_case_metrics(to_native(labels, meta).astype(np.int64), seg, meta["spacing"], compute_hd95=True)
        else:
            row = compute_case_metrics(labels.astype(np.int64), mask.astype(np.int64))
        row = {"case_id": case["case_id"], **row, "seconds": round(time.perf_counter() - started, 2)}
        rows.append(row)
        if native:
            print(f"[{index}/{len(cases)}] {case['case_id']} dice WT/TC/ET "
                  f"{row['dice_wt']:.3f}/{row['dice_tc']:.3f}/{row['dice_et']:.3f} ({row['seconds']}s)", flush=True)
    return rows


def summarize_rows(rows):
    metrics = [key for key in rows[0] if key.startswith(("dice_", "hd95_"))]
    summary = {"n_cases": len(rows), "metrics": {key: summarize([row[key] for row in rows]) for key in metrics}}
    summary["empty_cases"] = {
        region: {"gt_empty": sum(row[f"gt_empty_{region}"] for row in rows),
                 "pred_empty": sum(row[f"pred_empty_{region}"] for row in rows),
                 "one_side_empty": sum(row[f"gt_empty_{region}"] != row[f"pred_empty_{region}"] for row in rows)}
        for region in REGIONS}
    return summary


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_cases(args):
    cases = discover_brats_cases(Path(args.data_root))
    if not cases:
        raise SystemExit(f"No BraTS cases with *_seg.nii* found under {args.data_root}")
    folds = json.loads(Path(args.folds_file).read_text())["folds"]
    by_id = {case["case_id"]: case for case in cases}
    missing = [case_id for fold in folds for case_id in fold if case_id not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} fold case ids not found under --data-root, e.g. {missing[:3]}")
    val = [by_id[c] for c in folds[args.fold]]
    train = [by_id[c] for i, fold in enumerate(folds) if i != args.fold for c in fold]
    if args.limit_cases:
        train, val = train[: args.limit_cases], val[: max(1, args.limit_cases // 4)]
    return train, val


def checkpoint_dict(model, optimizer, scheduler, scaler, epoch, history, args):
    return {
        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch, "history": history,
        "config": {**{f"{r}_threshold": t for r, t in zip(REGIONS, THRESHOLDS)},
                   "preprocessing": "brain_bbox_sliding_window", "patch_size": list(args.patch_size),
                   "overlap": args.overlap, "input_channels": 9, "fold": args.fold,
                   "args": {k: v for k, v in vars(args).items() if k != "patch_size"}},
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--folds-file", required=True, help="JSON from scripts/make_folds.py")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cache-dir", required=True, help="local disk with ~25 GB free, e.g. /tmp/brats_cache")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--et-weight", type=float, default=1.1, help="ET loss weight multiplier")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--foreground-prob", type=float, default=1 / 3)
    parser.add_argument("--overlap", type=float, default=0.5, help="sliding-window overlap")
    parser.add_argument("--val-every", type=int, default=5, help="epochs between monitoring validations (0 = never)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", help="last.pt from an earlier session")
    parser.add_argument("--time-limit-hours", type=float, default=11.0,
                        help="stop after the epoch that would cross this, saving last.pt (Kaggle caps sessions at 12 h)")
    parser.add_argument("--limit-cases", type=int, default=0, help="smoke test on the first N training cases")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.patch_size = tuple(PreprocessingConfig().patch_size)
    return args


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    device = torch.device(args.device)
    args.amp = device.type == "cuda" and not args.no_amp
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cases, val_cases = split_cases(args)
    print(f"fold {args.fold}: {len(train_cases)} train / {len(val_cases)} held-out cases, device {device}, amp {args.amp}")
    build_cache(train_cases + val_cases, args.cache_dir, args.workers)

    loader = DataLoader(
        BraTSPatchDataset([c["case_id"] for c in train_cases], args.cache_dir, args.patch_size, args.foreground_prob),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0, generator=torch.Generator().manual_seed(args.seed))
    model = LATUPNet(in_channels=9, num_classes=3, use_se=True, dropout_rate=0.2).to(device)
    criterion = WeightedRegionDiceLoss(et_weight_multiplier=args.et_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    start_epoch, history = 1, []
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch, history = state["epoch"] + 1, state["history"]
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        losses = []
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp):
                loss = criterion(model(images), masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": optimizer.param_groups[0]["lr"],
               "train_seconds": round(time.perf_counter() - epoch_started, 1)}
        if args.val_every and (epoch % args.val_every == 0 or epoch == args.epochs):
            val_started = time.perf_counter()
            val_rows = evaluate(model, val_cases, args, device, native=False)
            row.update({f"val_dice_{r}": float(np.mean([v[f"dice_{r}"] for v in val_rows])) for r in REGIONS})
            row["val_seconds"] = round(time.perf_counter() - val_started, 1)
        history.append(row)
        print(json.dumps(row), flush=True)
        write_csv(out_dir / "history.csv", [{**{k: "" for h in history for k in h}, **h} for h in history])
        torch.save(checkpoint_dict(model, optimizer, scheduler, scaler, epoch, history, args), out_dir / "last.pt")

        elapsed_h = (time.perf_counter() - started) / 3600
        epoch_h = (time.perf_counter() - epoch_started) / 3600
        if epoch < args.epochs and elapsed_h + epoch_h > args.time_limit_hours:
            print(f"time limit: stopping after epoch {epoch} ({elapsed_h:.2f} h). "
                  f"Resume next session with --resume {out_dir / 'last.pt'}")
            return

    rows = evaluate(model, val_cases, args, device, native=True)
    write_csv(out_dir / "per_case.csv", rows)
    summary = {**summarize_rows(rows), "fold": args.fold, "epochs": args.epochs, "checkpoint": "last.pt (final epoch)",
               "protocol": "native space, BraTS empty-case conventions, sliding window over brain bbox"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
