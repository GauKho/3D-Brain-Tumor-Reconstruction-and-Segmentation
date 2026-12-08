import unittest

import numpy as np
import torch

from modules.model import LATUPNet, boundary_loss, eikonal_loss, sdf_l1_loss, sdf_mask_consistency_loss
from modules.preprocessing.dataset import EMPTY_REGION_SDF, region_sdf


def sphere_labels(shape=(40, 40, 40), radius=10):
    grid = np.indices(shape) - np.array(shape)[:, None, None, None] / 2
    labels = np.zeros(shape, dtype=np.int64)
    labels[(grid ** 2).sum(0) < radius ** 2] = 2
    labels[(grid ** 2).sum(0) < (radius / 2) ** 2] = 4
    return labels


class RegionSdfTests(unittest.TestCase):
    def test_signs_and_empty_region(self):
        labels = sphere_labels()
        sdf = region_sdf(labels)
        self.assertEqual(sdf.shape, (3, 40, 40, 40))
        self.assertTrue(np.all(sdf[0][labels > 0] < 0) and np.all(sdf[0][labels == 0] > 0))
        np.testing.assert_array_equal(sdf[0] < 0, labels > 0)
        self.assertLess(sdf[0][20, 20, 20], -9)  # centre is ~radius voxels deep
        np.testing.assert_array_equal(region_sdf(np.zeros((8, 8, 8), dtype=np.int64))[2], EMPTY_REGION_SDF)


class SdfLossTests(unittest.TestCase):
    def setUp(self):
        self.gt = torch.from_numpy(region_sdf(sphere_labels())).unsqueeze(0)
        self.labels = torch.from_numpy(sphere_labels())

    def test_l1_is_zero_on_the_clipped_target_and_weights_the_boundary(self):
        clipped = self.gt.clamp(-10, 10)
        self.assertEqual(float(sdf_l1_loss(clipped, self.gt, 10.0, boundary_weight=4.0)), 0.0)
        off_near = clipped + (clipped.abs() < 2).float()   # error only near the surface
        plain, weighted = sdf_l1_loss(off_near, self.gt, 10.0), sdf_l1_loss(off_near, self.gt, 10.0, 4.0)
        self.assertGreater(float(weighted), float(plain))

    def test_eikonal_small_for_a_distance_field_large_for_a_flat_one(self):
        true_distance = eikonal_loss(self.gt.clamp(-10, 10), self.gt, 10.0)
        flat = eikonal_loss(torch.zeros_like(self.gt), self.gt, 10.0)
        self.assertLess(float(true_distance), 0.05)
        self.assertAlmostEqual(float(flat), 1.0, places=3)

    def test_consistency_and_boundary_prefer_the_right_mask(self):
        clipped = self.gt.clamp(-10, 10)
        good_logits, bad_logits = -3.0 * clipped, 3.0 * clipped
        self.assertLess(float(sdf_mask_consistency_loss(clipped, good_logits)),
                        float(sdf_mask_consistency_loss(clipped, bad_logits)))
        self.assertLess(float(boundary_loss(good_logits, self.gt, 10.0)), float(boundary_loss(bad_logits, self.gt, 10.0)))


class ModelConfigTests(unittest.TestCase):
    def test_parameter_counts_match_the_proposal(self):
        count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        self.assertEqual(count(LATUPNet()), 2_993_539)
        self.assertEqual(count(LATUPNet(sdf_head=True)), 2_993_539 + 99)
        self.assertEqual(count(LATUPNet(lite=True)), 2_870_595)

    def test_sdf_head_output(self):
        model = LATUPNet(sdf_head=True, sdf_clip=10.0, lite=True).eval()
        with torch.no_grad():
            out = model(torch.randn(1, 9, 32, 32, 32))
        self.assertEqual(tuple(out.shape), (1, 6, 32, 32, 32))
        self.assertLessEqual(float(out[:, 3:].abs().max()), 10.0)

    def test_default_model_has_no_new_keys(self):
        """Old checkpoints load strict into the default model."""
        keys = LATUPNet().state_dict().keys()
        self.assertFalse(any(key.startswith("sdf_conv") for key in keys))


if __name__ == "__main__":
    unittest.main()
