import unittest

import numpy as np
import torch

from scripts.evaluate_brats import evaluate_case, legacy_mean, notebook_val_split, summarize_rows
from scripts.make_folds import make_folds


class EmptyModel(torch.nn.Module):
    """Stand-in for LATUPNet that predicts no tumor anywhere (fast, deterministic)."""

    def forward(self, x):
        return torch.full((x.shape[0], 3, *x.shape[2:]), -10.0)


def synthetic_case(shape=(240, 240, 155)):
    rng = np.random.default_rng(0)
    brain = np.zeros(shape, dtype=bool)
    brain[40:200, 30:210, 10:145] = True
    volumes = {name: np.where(brain, rng.uniform(100, 1000, shape), 0).astype(np.float32)
               for name in ("t1ce", "t2", "flair")}
    seg = np.zeros(shape, dtype=np.float32)
    seg[110:130, 110:130, 70:90] = 2  # tumor inside the 128^3 center crop
    seg[115:125, 115:125, 75:85] = 4
    seg[40:50, 120:130, 70:80] = 2  # tumor outside the crop along x (crop keeps 56..183)
    return volumes, seg


class EvaluateCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        volumes, seg = synthetic_case()
        cls.row = evaluate_case(EmptyModel(), volumes, (1.0, 1.0, 1.0), seg, (0.5, 0.5, 0.5), "cpu")

    def test_empty_prediction_scored_with_brats_convention(self):
        self.assertEqual(self.row["dice_wt"], 0.0)
        self.assertEqual(self.row["hd95_et"], 373.13)
        self.assertEqual(self.row["dice_tc"], 0.0)  # TC = labels 1|4, ET present so TC not empty
        self.assertTrue(self.row["pred_empty_wt"])

    def test_tumor_outside_crop_is_counted(self):
        self.assertEqual(self.row["gt_tumor_voxels_outside_crop"], 10 * 10 * 10)
        self.assertEqual(self.row["gt_tumor_voxels"], 20 * 20 * 20 + 1000)
        self.assertFalse(self.row["crop_gt_empty_wt"])

    def test_summary_runs_on_rows(self):
        summary = summarize_rows([self.row, self.row])
        self.assertEqual(summary["n_cases"], 2)
        self.assertEqual(summary["crop_loss"]["cases_with_tumor_outside_crop"], 2)
        self.assertEqual(summary["empty_cases"]["et"]["one_side_empty"], 2)


class LegacyProtocolTests(unittest.TestCase):
    def test_legacy_drops_empty_cases_like_old_metrics(self):
        rows = [
            {"crop_gt_empty_et": True, "crop_pred_empty_et": True, "crop_dice_et": 1.0, "crop_hd95_et": 0.0},
            {"crop_gt_empty_et": True, "crop_pred_empty_et": False, "crop_dice_et": 0.0, "crop_hd95_et": 373.13},
            {"crop_gt_empty_et": False, "crop_pred_empty_et": False, "crop_dice_et": 0.8, "crop_hd95_et": 4.0},
        ]
        self.assertEqual(legacy_mean(rows, "dice", "et"), (0.4, 2))
        self.assertEqual(legacy_mean(rows, "hd95", "et"), (4.0, 1))


class SplitTests(unittest.TestCase):
    def test_notebook_split_gives_73_of_368(self):
        cases = [{"case_id": f"BraTS20_Training_{i:03d}"} for i in range(368)]
        val = notebook_val_split(cases)
        self.assertEqual(len(val), 73)
        self.assertEqual(val, notebook_val_split(cases))

    def test_folds_cover_every_case_once_and_balance_grades(self):
        ids = [f"case_{i:03d}" for i in range(369)]
        grades = {case_id: ("LGG" if i < 76 else "HGG") for i, case_id in enumerate(ids)}
        folds = make_folds(ids, grades)
        flat = [c for fold in folds for c in fold]
        self.assertEqual(sorted(flat), ids)
        lgg = [sum(grades[c] == "LGG" for c in fold) for fold in folds]
        self.assertLessEqual(max(lgg) - min(lgg), 1)
        self.assertLessEqual(max(map(len, folds)) - min(map(len, folds)), 1)


if __name__ == "__main__":
    unittest.main()
