import unittest

import numpy as np

from modules.evaluation_metrics.mesh import mesh_from_volume, surface_metrics, taubin_smooth, topology_metrics

RADIUS = 12.0


def sphere_sdf(shape=(40, 40, 40), centre=(20.0, 20.0, 20.0), radius=RADIUS):
    grid = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shape], indexing="ij"))
    return np.linalg.norm(grid - np.asarray(centre, dtype=np.float32)[:, None, None, None], axis=0) - radius


class MeshMetricTests(unittest.TestCase):
    def test_sdf_sphere_mesh_is_closed_single_and_has_the_right_volume(self):
        vertices, faces = mesh_from_volume(sphere_sdf(), 0.0, outside=10.0)
        topology = topology_metrics(vertices, faces)
        self.assertTrue(topology["watertight"])
        self.assertEqual(topology["components"], 1)
        self.assertAlmostEqual(topology["mesh_volume_mm3"] / (4 / 3 * np.pi * RADIUS ** 3), 1.0, delta=0.02)

    def test_mask_touching_the_box_edge_still_gives_a_closed_mesh(self):
        mask = np.zeros((10, 10, 10), dtype=np.float32)
        mask[:5, 2:8, 2:8] = 1  # touches face z = 0
        vertices, faces = mesh_from_volume(mask, 0.5, outside=0.0)
        self.assertTrue(topology_metrics(vertices, faces)["watertight"])
        self.assertGreaterEqual(vertices[:, 0].min(), -0.5)  # pad offset removed: coordinates stay in volume space

    def test_surface_metrics_identity_and_shift(self):
        mesh = mesh_from_volume(sphere_sdf(), 0.0, outside=10.0)
        same = surface_metrics(mesh, mesh)
        self.assertEqual(same["surface_dice_1mm"], 1.0)
        self.assertEqual(same["assd"], 0.0)
        shifted = mesh_from_volume(sphere_sdf(centre=(21.5, 20.0, 20.0)), 0.0, outside=10.0)
        moved = surface_metrics(shifted, mesh)
        self.assertGreater(moved["assd"], 0.5)
        self.assertLess(moved["surface_dice_1mm"], 1.0)
        self.assertAlmostEqual(moved["surface_dice_2mm"], 1.0, delta=0.02)

    def test_taubin_removes_staircase_without_shrinking(self):
        mask = (sphere_sdf() < 0).astype(np.float32)
        vertices, faces = mesh_from_volume(mask, 0.5, outside=0.0)
        smoothed = taubin_smooth(vertices, faces)
        raw, smooth = topology_metrics(vertices, faces), topology_metrics(smoothed, faces)
        self.assertLess(smooth["dihedral_deg"], raw["dihedral_deg"])
        self.assertAlmostEqual(smooth["mesh_volume_mm3"] / raw["mesh_volume_mm3"], 1.0, delta=0.03)

    def test_empty_volume_gives_empty_mesh(self):
        vertices, faces = mesh_from_volume(np.zeros((8, 8, 8)), 0.5, outside=0.0)
        self.assertEqual(len(vertices), 0)
        self.assertEqual(len(faces), 0)



class EvalMeshSmokeTest(unittest.TestCase):
    def test_eval_mesh_on_a_trained_sdf_checkpoint(self):
        import json
        import tempfile
        from pathlib import Path

        import torch

        from modules.model import LATUPNet
        from scripts.eval_mesh import main as eval_mesh
        from tests.test_train import write_case

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for i in range(3):
                write_case(data, f"Case_{i:03d}", i)
            folds = Path(tmp) / "folds.json"
            folds.write_text(json.dumps({"folds": [["Case_000", "Case_001"], ["Case_002"]]}))
            common = ["--data-root", str(data), "--folds-file", str(folds), "--fold", "1",
                      "--cache-dir", str(Path(tmp) / "cache"), "--workers", "0"]
            # untrained weights: only the checkpoint format matters here, and training a step takes minutes on CPU/T4
            model_config = {"sdf_head": True, "sdf_clip": 10.0, "lite": False}
            (Path(tmp) / "D").mkdir()
            torch.save({"model_state_dict": LATUPNet(**model_config).state_dict(), "config": {"model": model_config}},
                       Path(tmp) / "D" / "last.pt")
            out = Path(tmp) / "mesh"
            eval_mesh(common + ["--out-dir", str(out), "--checkpoint", f"D={Path(tmp) / 'D' / 'last.pt'}"])
            result = json.loads((out / "summary_mesh.json").read_text())
            self.assertEqual(result["n_cases"], 1)
            for key in ("GT/WT/gt_taubin", "D/WT/mask_mc", "D/WT/mask_mc_taubin", "D/WT/sdf_mc"):
                self.assertIn(key, result["summary"])
            self.assertTrue((out / "per_case_mesh.csv").exists())


if __name__ == "__main__":
    unittest.main()
