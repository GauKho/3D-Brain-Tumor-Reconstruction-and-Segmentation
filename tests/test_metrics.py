import unittest
from pathlib import Path

import numpy as np
import torch

from modules.evaluation_metrics import HD95_EMPTY_PENALTY, compute_case_metrics, dice_binary, hd95_binary, summarize
from modules.model.latupnet import LATUPNet

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs" / "best_latupnet_wavelet_region3_sigmoid_priority1.pth"


def cube(shape=(32, 32, 32), start=8, size=10, shift=0):
    mask = np.zeros(shape, dtype=bool)
    mask[start + shift:start + shift + size, start:start + size, start:start + size] = True
    return mask


class BratsConventionTests(unittest.TestCase):
    def test_both_empty(self):
        empty = np.zeros((8, 8, 8), dtype=bool)
        self.assertEqual(dice_binary(empty, empty), 1.0)
        self.assertEqual(hd95_binary(empty, empty), 0.0)

    def test_one_empty(self):
        empty, full = np.zeros((32,) * 3, dtype=bool), cube()
        for pred, target in ((empty, full), (full, empty)):
            self.assertEqual(dice_binary(pred, target), 0.0)
            self.assertEqual(hd95_binary(pred, target), HD95_EMPTY_PENALTY)

    def test_identical_and_shifted(self):
        self.assertEqual(dice_binary(cube(), cube()), 1.0)
        self.assertEqual(hd95_binary(cube(), cube()), 0.0)
        hd = hd95_binary(cube(), cube(shift=2))
        self.assertGreater(hd, 0.0)
        self.assertLessEqual(hd, 2.0)
        self.assertAlmostEqual(dice_binary(cube(), cube(shift=2)), 0.8)

    def test_case_without_et_counts_as_perfect_and_is_flagged(self):
        labels = np.zeros((32,) * 3, dtype=np.int64)
        labels[cube()] = 2  # edema only: WT present, TC/ET absent
        metrics = compute_case_metrics(labels, labels, compute_hd95=True)
        self.assertEqual(metrics["dice_et"], 1.0)
        self.assertEqual(metrics["hd95_et"], 0.0)
        self.assertTrue(metrics["gt_empty_et"])
        self.assertFalse(metrics["gt_empty_wt"])
        self.assertTrue(all(np.isfinite(v) for k, v in metrics.items() if k.startswith(("dice", "hd95"))))

    def test_summarize_keeps_every_case(self):
        stats = summarize([1.0, 0.0, 0.5, 1.0])
        self.assertEqual(stats["n"], 4)
        self.assertAlmostEqual(stats["mean"], 0.625)
        self.assertAlmostEqual(stats["median"], 0.75)
        with self.assertRaises(ValueError):
            summarize([1.0, float("nan")])


class CheckpointLoadingTests(unittest.TestCase):
    @unittest.skipUnless(CHECKPOINT.exists(), "checkpoint not available")
    def test_trained_checkpoint_loads_strictly_into_modules_model(self):
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model_state_dict"]
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model = LATUPNet()
        model.load_state_dict(state, strict=True)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2_993_539)


if __name__ == "__main__":
    unittest.main()
