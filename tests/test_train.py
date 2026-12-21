import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch

from modules.preprocessing import discover_brats_cases
from modules.preprocessing.dataset import BraTSPatchDataset, cache_case, load_cached_case, sample_patch_start
from modules.preprocessing.pipeline import brain_bbox, preprocess_case_bbox
from modules.model import WeightedRegionDiceLoss, slice_delta_loss, slice_distance_weight
from scripts.train import compute_loss, main, sliding_window_logits, to_native, window_starts

SHAPE = (136, 144, 132)  # smaller than BraTS so the CPU test stays fast; each axis still >= the 128 patch


def write_case(root, name, seed):
    rng = np.random.default_rng(seed)
    case_dir = Path(root) / name
    case_dir.mkdir(parents=True)
    brain = np.zeros(SHAPE, dtype=bool)
    brain[20:110, 4:140, 10:120] = True  # y extent 136 > 128, so the sliding window needs 2 steps on that axis
    for modality in ("t1", "t1ce", "t2", "flair"):
        volume = np.where(brain, rng.uniform(100, 1000, SHAPE), 0).astype(np.float32)
        nib.save(nib.Nifti1Image(volume, np.eye(4)), str(case_dir / f"{name}_{modality}.nii.gz"))
    seg = np.zeros(SHAPE, dtype=np.float32)
    seg[50:70, 60:85, 50:70] = 2
    seg[55:65, 65:80, 55:65] = 1
    seg[58:62, 70:75, 58:62] = 4
    nib.save(nib.Nifti1Image(seg, np.eye(4)), str(case_dir / f"{name}_seg.nii.gz"))
    return seg.astype(np.int64)


class GeometryTests(unittest.TestCase):
    def test_brain_bbox_grows_small_boxes_and_keeps_large_ones(self):
        mask = np.zeros((240, 240, 155), dtype=bool)
        mask[100:150, 20:220, 0:5] = True
        box = brain_bbox(mask, (128, 128, 128))
        self.assertEqual([high - low for low, high in box], [128, 200, 128])
        self.assertEqual(box[1], (20, 220))
        self.assertEqual(box[2], (0, 128))  # pushed inside the volume, not centred past the edge
        self.assertTrue(box[0][0] <= 100 and box[0][1] >= 150)

    def test_window_starts_cover_the_axis(self):
        self.assertEqual(window_starts(128, 128, 64), [0])
        self.assertEqual(window_starts(200, 128, 64), [0, 64, 72])

    def test_sliding_window_stitches_exactly(self):
        class FirstThree(torch.nn.Module):
            def forward(self, x):
                return x[:, :3]

        image = np.random.default_rng(0).normal(size=(9, 20, 17, 12)).astype(np.float32)
        logits = sliding_window_logits(FirstThree(), image, (8, 8, 8), 0.5, torch.device("cpu"), amp=False)
        np.testing.assert_allclose(logits.numpy(), image[:3], rtol=1e-6)

    def test_foreground_sampling_hits_tumor(self):
        mask = np.zeros((160, 160, 160), dtype=np.uint8)
        mask[150:155, 2:6, 80:84] = 4
        rng = np.random.default_rng(0)
        for _ in range(20):
            start = sample_patch_start(mask, (128, 128, 128), rng, foreground_prob=1.0)
            patch = mask[start[0]:start[0] + 128, start[1]:start[1] + 128, start[2]:start[2] + 128]
            self.assertTrue(patch.any())
            self.assertTrue(np.all(start >= 0) and np.all(start + 128 <= 160))


class LossTests(unittest.TestCase):
    def test_mask_loss_penalises_regions_flooding_a_patch_that_lacks_them(self):
        # Dice alone scores this patch identically whether TC/ET are off or everywhere (phase-1 v1 flooding).
        mask = torch.zeros(1, 32, 32, 32, dtype=torch.long)
        mask[0, 8:16, 8:16, 8:16] = 2  # WT only
        args = SimpleNamespace(sdf_head=False, lambda_boundary=0.0, lambda_delta=0.0, distance_weight=0.0)
        losses, grads = [], []
        for inner in (-6.0, 6.0):
            logits = torch.full((1, 3, 32, 32, 32), -6.0)
            logits[0, 0, 8:16, 8:16, 8:16] = 6.0
            logits[:, 1:] = inner
            logits.requires_grad_()
            total, _ = compute_loss(logits, {"mask": mask}, WeightedRegionDiceLoss(), args, ramp=1.0)
            total.backward()
            losses.append(float(total))
            grads.append(float(logits.grad[:, 1:].abs().max()))
        self.assertGreater(losses[1], losses[0] + 1.0)
        self.assertGreater(grads[1], 1e-8)


class SliceDeltaLossTests(unittest.TestCase):
    def setUp(self):
        self.target = torch.zeros(1, 3, 8, 8, 10)
        self.target[:, :, 2:6, 2:6, 3:7] = 1.0

    def test_zero_when_prediction_matches_and_bounded_otherwise(self):
        perfect = (self.target * 2 - 1) * 20.0
        self.assertLess(float(slice_delta_loss(perfect, self.target)), 1e-6)
        wrong = torch.full_like(self.target, -20.0)  # predicts nothing: misses every change
        self.assertAlmostEqual(float(slice_delta_loss(wrong, self.target)), 1.0, places=4)

    def test_penalises_a_missing_slice_more_than_a_matching_one(self):
        good = (self.target * 2 - 1) * 5.0
        gap = good.clone()
        gap[..., 4] = -5.0  # tumour vanishes on one slice between acquired ones
        self.assertGreater(float(slice_delta_loss(gap, self.target)), float(slice_delta_loss(good, self.target)) + 0.1)
        gap.requires_grad_()
        slice_delta_loss(gap, self.target).backward()
        self.assertGreater(float(gap.grad[..., 4].abs().max()), 0.0)

    def test_k0b_and_k1_draw_full_volumes_a_third_of_the_time(self):
        from scripts.train import PRESETS
        for config in ("K0b", "K1"):
            ks = PRESETS[config]["sparse_k"]
            self.assertAlmostEqual(ks.count(1) / len(ks), 1 / 3)
            self.assertEqual(set(ks), set(PRESETS["K0"]["sparse_k"]))
        self.assertEqual(PRESETS["K1"]["lambda_delta"], 1.0)
        self.assertNotIn("lambda_delta", PRESETS["K0b"])
        # A-aug differs from K1 only by the slice-mask channel, so K1 - A-aug isolates it
        self.assertEqual({**PRESETS["A-aug"], "in_channels": 4}, PRESETS["K1"])


class SliceDistanceWeightTests(unittest.TestCase):
    def test_weight_grows_with_distance_to_acquired_slices(self):
        mask = torch.zeros(2, 4, 4, 9)
        mask[0, :, :, [0, 4, 8]] = 1.0  # k = 4: distances 0 1 2 1 0 1 2 1 0
        mask[1] = 1.0                    # full volume
        weight = slice_distance_weight(mask, 1.0)
        self.assertEqual(tuple(weight.shape), (2, 1, 1, 1, 9))
        np.testing.assert_allclose(weight[0].flatten().numpy(), [1, 1.5, 2, 1.5, 1, 1.5, 2, 1.5, 1])
        np.testing.assert_allclose(weight[1].flatten().numpy(), 1.0)

    def test_k2_bce_equals_plain_bce_on_full_volumes(self):
        mask = torch.zeros(1, 16, 16, 16, dtype=torch.long)
        mask[0, 4:10, 4:10, 4:10] = 4
        logits = torch.randn(1, 3, 16, 16, 16)
        batch = {"mask": mask, "image": torch.ones(1, 4, 16, 16, 16)}
        base = SimpleNamespace(sdf_head=False, lambda_boundary=0.0, lambda_delta=0.0, distance_weight=0.0)
        k2 = SimpleNamespace(**{**vars(base), "distance_weight": 1.0})
        _, plain = compute_loss(logits, batch, WeightedRegionDiceLoss(), base, ramp=1.0)
        _, weighted = compute_loss(logits, batch, WeightedRegionDiceLoss(), k2, ramp=1.0)
        self.assertAlmostEqual(plain["bce"], weighted["bce"], places=5)
        batch["image"][:, 3] = 0.0
        batch["image"][:, 3, :, :, ::4] = 1.0  # sparse: errors away from acquired slices now count more
        _, sparse = compute_loss(logits, batch, WeightedRegionDiceLoss(), k2, ramp=1.0)
        self.assertNotAlmostEqual(plain["bce"], sparse["bce"], places=4)


class PipelineTests(unittest.TestCase):
    def test_bbox_preprocessing_round_trips_to_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            seg = write_case(tmp, "Case_000", 0)
            case = discover_brats_cases(Path(tmp))[0]
            image, mask, brain, meta = preprocess_case_bbox(case)
            self.assertEqual(image.shape, (9, 128, 136, 128))
            self.assertEqual(mask.shape, brain.shape)
            np.testing.assert_array_equal(to_native(mask.astype(np.uint8), meta), seg)

            cache_case(case, Path(tmp) / "cache")
            cached_image, cached_mask, cached_brain, cached_meta = load_cached_case("Case_000", Path(tmp) / "cache")
            self.assertEqual(cached_image.dtype, np.float16)
            np.testing.assert_array_equal(cached_mask, mask)
            self.assertEqual(cached_meta["bbox"], [list(b) for b in meta["bbox"]])
            item = BraTSPatchDataset(["Case_000"], Path(tmp) / "cache")[0]
            self.assertEqual(tuple(item["image"].shape), (9, 128, 128, 128))
            self.assertEqual(item["mask"].dtype, torch.int64)
            del cached_image, cached_mask, cached_brain  # Windows cannot delete files that are still memory-mapped


@unittest.skipUnless(torch.cuda.is_available() or os.environ.get("RUN_SLOW"),
                     "~14 min on CPU; runs on GPU or with RUN_SLOW=1")
class TrainSmokeTest(unittest.TestCase):
    def test_train_resume_and_native_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for i in range(3):
                write_case(data, f"Case_{i:03d}", i)
            folds = Path(tmp) / "folds.json"
            folds.write_text(json.dumps({"folds": [["Case_000", "Case_001"], ["Case_002"]]}))
            out = Path(tmp) / "out"
            common = ["--data-root", str(data), "--folds-file", str(folds), "--fold", "1", "--cache-dir",
                      str(Path(tmp) / "cache"), "--out-dir", str(out), "--workers", "0", "--val-every", "1"]

            main(common + ["--epochs", "2", "--time-limit-hours", "0"])  # stops after epoch 1 on the time limit
            self.assertEqual(torch.load(out / "last.pt", weights_only=False)["epoch"], 1)
            self.assertFalse((out / "summary.json").exists())

            main(common + ["--epochs", "2", "--resume", str(out / "last.pt")])
            with (out / "history.csv").open() as handle:
                history = list(csv.DictReader(handle))
            self.assertEqual([row["epoch"] for row in history], ["1", "2"])
            self.assertIn("val_dice_et", history[0])
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["n_cases"], 1)
            self.assertIn("hd95_et", summary["metrics"])

    def test_configs_a_and_k0_train_and_evaluate_on_their_channels(self):
        for config, channels in (("A", 3), ("K0", 4), ("K1", 4), ("K2", 4), ("A-aug", 3)):
            with self.subTest(config), tempfile.TemporaryDirectory() as tmp:
                data = Path(tmp) / "data"
                for i in range(3):
                    write_case(data, f"Case_{i:03d}", i)
                folds = Path(tmp) / "folds.json"
                folds.write_text(json.dumps({"folds": [["Case_000", "Case_001"], ["Case_002"]]}))
                out = Path(tmp) / "out"
                main(["--data-root", str(data), "--folds-file", str(folds), "--fold", "1", "--cache-dir",
                      str(Path(tmp) / "cache"), "--out-dir", str(out), "--workers", "0", "--val-every", "0",
                      "--epochs", "1", "--config", config])
                state = torch.load(out / "last.pt", weights_only=False)
                self.assertEqual(state["config"]["model"]["in_channels"], channels)
                self.assertEqual(state["model_state_dict"]["pc_block.shared_conv.weight"].shape[1], channels)
                self.assertEqual(json.loads((out / "summary.json").read_text())["config"], config)
                with (out / "history.csv").open() as handle:
                    row = next(csv.DictReader(handle))
                self.assertEqual(bool(row.get("loss_delta")), config in ("K1", "K2", "A-aug"))

    def test_k0_patches_are_sparse_mri_plus_slice_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_case(Path(tmp) / "data", "Case_000", 0)
            case = discover_brats_cases(Path(tmp) / "data")[0]
            cache_case(case, Path(tmp) / "cache")
            torch.manual_seed(0)
            dataset = BraTSPatchDataset(["Case_000"], Path(tmp) / "cache", augment=False, sparse_k=(5,))
            image = dataset[0]["image"].numpy()
            self.assertEqual(image.shape[0], 4)
            acquired = image[3, 0, 0, :] == 1
            self.assertTrue(np.all(image[3] == acquired[None, None, :]))
            self.assertTrue(set(np.diff(np.flatnonzero(acquired))) == {5})
            # between two acquired slices, every slice is a blend of them
            z = np.flatnonzero(acquired)[0]
            mid = image[:3, :, :, z + 2]
            expected = 0.6 * image[:3, :, :, z] + 0.4 * image[:3, :, :, z + 5]
            np.testing.assert_allclose(mid, expected, atol=1e-4)  # thin or thick: linear between acquired slices

    def test_a_aug_patches_are_sparse_mri_without_slice_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_case(Path(tmp) / "data", "Case_000", 0)
            case = discover_brats_cases(Path(tmp) / "data")[0]
            cache_case(case, Path(tmp) / "cache")
            torch.manual_seed(0)
            sparse = BraTSPatchDataset(["Case_000"], Path(tmp) / "cache", augment=False, sparse_k=(5,))[0]["image"]
            torch.manual_seed(0)
            no_mask = BraTSPatchDataset(["Case_000"], Path(tmp) / "cache", augment=False, sparse_k=(5,),
                                        in_channels=3)[0]["image"]
            self.assertEqual(no_mask.shape[0], 3)
            torch.testing.assert_close(no_mask, sparse[:3])  # same patch, k, offset and profile; only the mask is gone

    def test_dprime_config_logs_sdf_terms_and_meshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for i in range(3):
                write_case(data, f"Case_{i:03d}", i)
            folds = Path(tmp) / "folds.json"
            folds.write_text(json.dumps({"folds": [["Case_000", "Case_001"], ["Case_002"]]}))
            out = Path(tmp) / "out"
            main(["--data-root", str(data), "--folds-file", str(folds), "--fold", "1", "--cache-dir",
                  str(Path(tmp) / "cache"), "--out-dir", str(out), "--workers", "0", "--val-every", "1",
                  "--epochs", "1", "--config", "Dp", "--aux-warmup", "0"])
            with (out / "history.csv").open() as handle:
                row = next(csv.DictReader(handle))
            for name in ("loss_dice", "loss_bce", "loss_sdf", "loss_eik", "loss_cons", "loss_boundary", "val_sdf_dice_wt"):
                self.assertNotEqual(row[name], "", name)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["config"], "Dp")
            self.assertIn("mesh_vertices_wt", summary["metrics"])
            state = torch.load(out / "last.pt", weights_only=False)
            self.assertTrue(state["config"]["model"]["sdf_head"])


if __name__ == "__main__":
    unittest.main()
