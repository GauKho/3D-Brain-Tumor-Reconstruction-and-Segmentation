import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from modules.evaluation_metrics import compute_case_metrics, relabel_small_et
from scripts.postprocess_et import apply_threshold, choose_threshold, score


def labels_with_et(et_voxels):
    labels = np.zeros((20, 20, 20), dtype=np.int64)
    labels[2:12, 2:12, 2:12] = 2
    labels[4:10, 4:10, 4:10] = 1
    labels.reshape(-1)[np.flatnonzero(labels == 1)[:et_voxels]] = 4
    return labels


class EtPostprocessTests(unittest.TestCase):
    def test_relabel_keeps_wt_and_tc(self):
        pred = labels_with_et(10)
        after = relabel_small_et(pred, 50)
        self.assertFalse((after == 4).any())
        np.testing.assert_array_equal(after > 0, pred > 0)
        np.testing.assert_array_equal(np.isin(after, (1, 4)), np.isin(pred, (1, 4)))
        np.testing.assert_array_equal(relabel_small_et(pred, 10), pred)  # not below the threshold

    def test_offline_rule_matches_relabelling_the_labels(self):
        for gt_et in (0, 30):
            for pred_et in (5, 40, 150):
                for threshold in (0, 50, 500):
                    gt, pred = labels_with_et(gt_et), labels_with_et(pred_et)
                    row = compute_case_metrics(pred, gt, compute_hd95=True)
                    row["pred_voxels_et"] = int((pred == 4).sum())
                    expected = compute_case_metrics(relabel_small_et(pred, threshold), gt, compute_hd95=True)
                    got = apply_threshold(row, threshold)
                    for key in ("dice_et", "hd95_et", "pred_empty_et", "dice_tc", "dice_wt"):
                        self.assertAlmostEqual(float(got[key]), float(expected[key]), msg=(gt_et, pred_et, threshold, key))

    def test_score_counts_fixed_and_removed_cases(self):
        rows = [
            {"dice_et": 0.0, "hd95_et": 373.13, "gt_empty_et": True, "pred_empty_et": False, "pred_voxels_et": 80},
            {"dice_et": 0.4, "hd95_et": 9.0, "gt_empty_et": False, "pred_empty_et": False, "pred_voxels_et": 90},
            {"dice_et": 0.9, "hd95_et": 2.0, "gt_empty_et": False, "pred_empty_et": False, "pred_voxels_et": 5000},
        ]
        entry = score(rows, 100)
        self.assertEqual((entry["fixed_false_et"], entry["removed_true_et"], entry["false_et_left"]), (1, 1, 0))
        self.assertAlmostEqual(entry["dice_et"]["mean"], (1.0 + 0.0 + 0.9) / 3)

    def test_choose_threshold_prefers_smallest_on_ties(self):
        sweep = [{"threshold": t, "dice_et": {"mean": m}} for t, m in ((0, 0.70), (200, 0.75), (500, 0.75))]
        self.assertEqual(choose_threshold(sweep), 200)


class PostprocessSmokeTest(unittest.TestCase):
    def test_script_runs_on_an_untrained_checkpoint(self):
        from modules.model import LATUPNet
        from scripts.postprocess_et import main
        from tests.test_train import write_case

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for i in range(3):
                write_case(data, f"Case_{i:03d}", i)
            folds = Path(tmp) / "folds.json"
            folds.write_text(json.dumps({"folds": [["Case_000", "Case_001"], ["Case_002"]]}))
            model_config = {"sdf_head": False, "sdf_clip": 10.0, "lite": False}
            checkpoint = Path(tmp) / "last.pt"
            torch.save({"model_state_dict": LATUPNet(**model_config).state_dict(), "config": {"model": model_config}},
                       checkpoint)
            out = Path(tmp) / "et"
            main(["--data-root", str(data), "--folds-file", str(folds), "--fold", "1", "--cache-dir",
                  str(Path(tmp) / "cache"), "--out-dir", str(out), "--checkpoint", str(checkpoint), "--workers", "0"])
            result = json.loads((out / "summary_et.json").read_text())
            self.assertEqual((result["n_tune"], result["n_heldout"]), (2, 1))
            self.assertEqual(set(result["heldout"]), {"none", "tuned", "literature_500"})
            self.assertTrue((out / "heldout_per_case.csv").exists())


if __name__ == "__main__":
    unittest.main()
