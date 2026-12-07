"""Create a fixed 5-fold split of BraTS cases, stratified by HGG/LGG when name_mapping.csv is present.

Example (Kaggle):
    python scripts/make_folds.py --data-root /kaggle/input/brats20-dataset-training-validation \
        --out splits/brats2020_5fold.json
"""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.preprocessing.discovery import discover_brats_cases  # noqa: E402


def read_grades(data_root):
    """Map case id -> grade from BraTS name_mapping.csv; empty dict if the file is missing."""
    grades = {}
    for path in Path(data_root).rglob("name_mapping.csv"):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                case_id, grade = row.get("BraTS_2020_subject_ID"), row.get("Grade")
                if case_id and grade:
                    grades[case_id.strip()] = grade.strip()
    return grades


def make_folds(case_ids, grades, n_folds=5, seed=42):
    """Shuffle within each grade, then deal cases round-robin so every fold gets a similar HGG/LGG mix."""
    groups = defaultdict(list)
    for case_id in sorted(case_ids):
        groups[grades.get(case_id, "unknown")].append(case_id)
    rng = random.Random(seed)
    folds = [[] for _ in range(n_folds)]
    offset = 0
    for grade in sorted(groups):
        members = groups[grade]
        rng.shuffle(members)
        for index, case_id in enumerate(members):
            folds[(index + offset) % n_folds].append(case_id)
        offset += len(members)
    return [sorted(fold) for fold in folds]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default="splits/brats2020_5fold.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    case_ids = [case["case_id"] for case in discover_brats_cases(Path(args.data_root))]
    if not case_ids:
        raise SystemExit(f"No BraTS cases with *_seg.nii* found under {args.data_root}")
    grades = read_grades(args.data_root)
    folds = make_folds(case_ids, grades, args.folds, args.seed)
    stats = [{g: sum(grades.get(c, "unknown") == g for c in fold) for g in sorted(set(grades.values()) | {"unknown"})}
             for fold in folds]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": args.seed, "n_cases": len(case_ids), "stratified": bool(grades),
                               "fold_grade_counts": stats, "folds": folds}, indent=2))
    print(f"{len(case_ids)} cases -> {out}; per-fold grade counts: {stats}")


if __name__ == "__main__":
    main()
