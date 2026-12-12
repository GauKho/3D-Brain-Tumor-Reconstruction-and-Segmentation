import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from modules.preprocessing.discovery import discover_brats_cases
from modules.preprocessing.pipeline import preprocess_case_bbox
from modules.preprocessing.sparse import distance_to_kept, kept_slices, model_input, sparse_slices
from tests.test_train import write_case


class SparseSliceTests(unittest.TestCase):
    def setUp(self):
        self.volume = np.random.default_rng(0).uniform(0, 1, (6, 5, 20)).astype(np.float32)

    def test_k1_is_identity(self):
        np.testing.assert_array_equal(sparse_slices(self.volume, 1, 0), self.volume)
        np.testing.assert_array_equal(sparse_slices(self.volume, 1, 0, thick=True), self.volume)

    def test_kept_slices_survive_and_gaps_are_linear(self):
        out = sparse_slices(self.volume, 3, 1)  # kept z = 1, 4, 7, ..., 19
        np.testing.assert_allclose(out[:, :, [1, 4, 19]], self.volume[:, :, [1, 4, 19]], rtol=1e-6)
        np.testing.assert_allclose(out[:, :, 2], self.volume[:, :, 1] * 2 / 3 + self.volume[:, :, 4] / 3, rtol=1e-5)
        np.testing.assert_allclose(out[:, :, 0], self.volume[:, :, 1])  # before the first kept slice: copy it

    def test_output_depends_only_on_acquired_slices(self):
        kept = kept_slices(20, 5, 2)
        other = self.volume.copy()
        other[:, :, np.setdiff1d(np.arange(20), kept)] = 123.0
        np.testing.assert_array_equal(sparse_slices(self.volume, 5, 2), sparse_slices(other, 5, 2))

    def test_thick_slice_is_the_slab_mean(self):
        out = sparse_slices(self.volume, 3, 1, thick=True)  # slab of z = 4 is 3..5
        np.testing.assert_allclose(out[:, :, 4], self.volume[:, :, 3:6].mean(axis=2), rtol=1e-6)

    def test_model_input_adds_slice_mask_for_four_channel_models(self):
        image = np.zeros((9, 2, 2, 6), dtype=np.float32)
        self.assertEqual(model_input(image, 3).shape[0], 3)
        out = model_input(image, 4, [True, False, False, True, False, False])
        self.assertEqual(out.shape, (4, 2, 2, 6))
        np.testing.assert_array_equal(out[3, 1, 1], [1, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(model_input(image, 4)[3], 1)

    def test_channel_first_volumes_sparsify_along_z(self):
        stacked = np.stack([self.volume, 2 * self.volume])
        out = sparse_slices(stacked, 3, 1, thick=True)
        np.testing.assert_allclose(out[1], 2 * sparse_slices(self.volume, 3, 1, thick=True), rtol=1e-5)

    def test_distance_to_kept(self):
        np.testing.assert_array_equal(distance_to_kept(8, [1, 5]), [1, 0, 1, 2, 1, 0, 1, 2])

    def test_preprocessing_never_sees_dropped_slices(self):
        """Brain mask, normalisation and wavelets run after sparsification, so dropped slices cannot leak."""
        with tempfile.TemporaryDirectory() as tmp:
            for root in ("a", "b"):
                write_case(Path(tmp) / root, "Case_000", 0)
            kept = kept_slices(132, 5, 3)
            for path in (Path(tmp) / "b" / "Case_000").glob("*_t*.nii.gz"):  # also matches t1ce, t2
                image = nib.load(str(path))
                data = image.get_fdata(dtype=np.float32)
                data[:, :, np.setdiff1d(np.arange(data.shape[2]), kept)] *= 3.0
                nib.save(nib.Nifti1Image(data, image.affine), str(path))
            for path in (Path(tmp) / "b" / "Case_000").glob("*_flair.nii.gz"):
                image = nib.load(str(path))
                data = image.get_fdata(dtype=np.float32)
                data[:, :, np.setdiff1d(np.arange(data.shape[2]), kept)] += 50.0
                nib.save(nib.Nifti1Image(data, image.affine), str(path))
            outputs = [preprocess_case_bbox(discover_brats_cases(Path(tmp) / root)[0], require_mask=False,
                                            transform=lambda a: sparse_slices(a, 5, 3))[0] for root in ("a", "b")]
            np.testing.assert_array_equal(outputs[0], outputs[1])


class SparseBenchmarkSmokeTest(unittest.TestCase):
    def test_benchmark_runs_on_an_untrained_checkpoint(self):
        from modules.model import LATUPNet
        from scripts.sparse_benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for i in range(3):
                write_case(data, f"Case_{i:03d}", i)
            folds = Path(tmp) / "folds.json"
            folds.write_text(json.dumps({"folds": [["Case_000", "Case_001"], ["Case_002"]]}))
            checkpoints = []
            for name, channels in (("A", 3), ("K0", 4)):
                config = {"in_channels": channels, "sdf_head": False, "sdf_clip": 10.0, "lite": False}
                checkpoint = Path(tmp) / f"{name}.pt"
                torch.save({"model_state_dict": LATUPNet(**config).state_dict(), "config": {"model": config}}, checkpoint)
                checkpoints += ["--checkpoint", f"{name}={checkpoint}"]
            out = Path(tmp) / "sparse"
            main(["--data-root", str(data), "--folds-file", str(folds), "--fold", "1", "--out-dir", str(out),
                  *checkpoints, "--k", "1", "3", "--workers", "0"])
            result = json.loads((out / "summary.json").read_text())
            self.assertEqual(set(result["summary"]), {f"{m}/k{k}" for m in ("A", "K0") for k in ("1/thin", "3/thin", "3/thick")})
            self.assertIn("dice_wt_d0", result["summary"]["A/k3/thin"])


if __name__ == "__main__":
    unittest.main()
