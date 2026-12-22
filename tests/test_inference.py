import base64
import io
import json
import os
import re
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image

from webapp.app import (
    DEFAULT_MODEL_ID,
    MODEL_SPECS,
    THICK_SLICE_MODEL_ID,
    cases,
    cases_lock,
    diagnose,
    model_services,
    preview_with_recommendation,
    register_case,
    status,
)
from webapp.inference import (
    BBoxModelService,
    CaseData,
    ModelService,
    acquired_axial_slices,
    apply_crop_pad,
    build_result_slice,
    create_spatial_transform,
    inverse_crop_pad_resample,
    load_case,
    normalize_minmax_volume,
    preprocess,
    region_probabilities_to_brats_labels,
)


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "BraTS20_Validation_031_t1ce.nii"
CHECKPOINT = ROOT / "outputs" / "best_latupnet_wavelet_region3_sigmoid_priority1.pth"
A_CHECKPOINT = MODEL_SPECS["latupnet-a"]["checkpoint"]
K1_CHECKPOINT = MODEL_SPECS["latupnet-k1"]["checkpoint"]
TRAINING_NOTEBOOK = ROOT / "latupnet-wavelet-preprocessing-for-brats.ipynb"


class IdCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []

    def handle_starttag(self, _tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.append(attributes["id"])


class SpatialTransformTests(unittest.TestCase):
    def test_center_pad_and_inverse_preserve_center_and_edges(self):
        shape = (64, 80, 96)
        volume = np.zeros(shape, dtype=np.uint8)
        markers = ((0, 0, 0), (32, 40, 48), (63, 79, 95))
        for value, position in enumerate(markers, start=1):
            volume[position] = value

        transform = create_spatial_transform(shape, (1, 1, 1))
        model_volume = apply_crop_pad(volume, transform)
        restored = inverse_crop_pad_resample(model_volume, transform)

        np.testing.assert_array_equal(restored, volume)
        self.assertEqual(model_volume.shape, (128, 128, 128))

    def test_center_crop_and_inverse_keep_retained_boundary_markers(self):
        shape = (160, 150, 140)
        transform = create_spatial_transform(shape, (1, 1, 1))
        volume = np.zeros(shape, dtype=np.uint8)
        starts = tuple(bounds[0] for bounds in transform.source_bounds)
        stops = tuple(bounds[1] - 1 for bounds in transform.source_bounds)
        center = tuple(size // 2 for size in shape)
        volume[starts] = 1
        volume[center] = 2
        volume[stops] = 3

        restored = inverse_crop_pad_resample(apply_crop_pad(volume, transform), transform)

        self.assertEqual(int(restored[starts]), 1)
        self.assertEqual(int(restored[center]), 2)
        self.assertEqual(int(restored[stops]), 3)
        self.assertEqual(int(restored[0, 0, 0]), 0)

    def test_normalization_keeps_background_zero(self):
        volume = np.zeros((4, 4, 4), dtype=np.float32)
        volume[1, 1, 1] = 10
        volume[2, 2, 2] = 20

        normalized = normalize_minmax_volume(volume)

        self.assertEqual(float(normalized[0, 0, 0]), 0.0)
        self.assertEqual(float(normalized[1, 1, 1]), 0.0)
        self.assertEqual(float(normalized[2, 2, 2]), 1.0)

    def test_preprocess_builds_nine_channels_and_preserves_background(self):
        shape = (40, 44, 48)
        x, y, z = np.indices(shape, dtype=np.float32)
        support = np.zeros(shape, dtype=bool)
        support[8:32, 9:35, 10:38] = True
        t1ce = np.zeros(shape, dtype=np.float32)
        t2 = np.zeros(shape, dtype=np.float32)
        flair = np.zeros(shape, dtype=np.float32)
        t1ce[support] = x[support] + 0.2 * y[support]
        t2[support] = y[support] + 0.3 * z[support]
        flair[support] = z[support] + 0.4 * x[support]
        volumes = {
            "t1ce": t1ce,
            "t2": t2,
            "flair": flair,
        }

        result = preprocess(volumes, spacing=(1.0, 1.0, 1.0))

        self.assertEqual(result.tensor.shape, (9, 128, 128, 128))
        self.assertTrue(np.isfinite(result.tensor).all())
        self.assertFalse(np.any(result.tensor[:, ~result.brain_mask]))
        self.assertGreaterEqual(float(result.tensor.min()), 0.0)
        self.assertLessEqual(float(result.tensor.max()), 1.0)
        self.assertTrue(np.all(np.count_nonzero(result.tensor[3:], axis=(1, 2, 3)) > 0))

    def test_region_predictions_preserve_et_inside_tc_inside_wt(self):
        probabilities = torch.zeros((1, 3, 2, 2, 2), dtype=torch.float32)
        probabilities[0, 0, 0, 0, 0] = 0.9
        probabilities[0, 1, 0, 0, 1] = 0.9
        probabilities[0, 2, 0, 1, 0] = 0.9

        labels = region_probabilities_to_brats_labels(probabilities)[0].numpy()

        self.assertEqual(int(labels[0, 0, 0]), 2)
        self.assertEqual(int(labels[0, 0, 1]), 1)
        self.assertEqual(int(labels[0, 1, 0]), 4)
        self.assertEqual(set(np.unique(labels).tolist()), {0, 1, 2, 4})


@unittest.skipUnless(CHECKPOINT.exists(), "Missing the wavelet Studio checkpoint")
class CheckpointContractTests(unittest.TestCase):
    def test_wavelet_checkpoint_loads_exact_nine_channel_three_region_model(self):
        service = ModelService(CHECKPOINT, model_id="latup-net-wavelet", model_name="Latup-net-wavelet (cũ)")
        model = service.load()

        self.assertEqual(model.pc_block.shared_conv.in_channels, 9)
        self.assertEqual(model.final_conv.out_channels, 3)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 2_993_539)
        self.assertEqual(service.region_thresholds, (0.5, 0.5, 0.5))

    def test_fixed_checkpoint_exposes_training_contract(self):
        service = ModelService(CHECKPOINT)
        service.load()
        self.assertEqual(
            service.checkpoint_config.get("output_representation"),
            "WT_TC_ET_regions",
        )


@unittest.skipUnless(A_CHECKPOINT.exists() and K1_CHECKPOINT.exists(), "Missing the A/K1 Studio checkpoints")
class BBoxCheckpointTests(unittest.TestCase):
    def test_a_and_k1_load_with_their_training_config(self):
        for checkpoint, config, channels in ((A_CHECKPOINT, "A", 3), (K1_CHECKPOINT, "K1", 4)):
            with self.subTest(config=config):
                service = BBoxModelService(checkpoint, model_id=config, model_name=config)
                model = service.load()
                self.assertEqual(model.in_channels, channels)
                self.assertEqual(model.final_conv.out_channels, 3)
                self.assertEqual(service.checkpoint_config["train_config"], config)
                self.assertEqual(service.checkpoint_config["preprocessing"], "brain_bbox_sliding_window")
                self.assertEqual(service.region_thresholds, (0.5, 0.5, 0.5))

    def test_wavelet_checkpoint_is_refused(self):
        if not CHECKPOINT.exists():
            self.skipTest("Missing the wavelet Studio checkpoint")
        with self.assertRaises(ValueError):
            BBoxModelService(CHECKPOINT, model_id="x", model_name="x").load()


def synthetic_case(directory, spacing):
    """Ellipsoid 'brain' of noise, saved as T1ce/T2/FLAIR NIfTI with the given voxel spacing."""
    rng = np.random.default_rng(0)
    shape = (240, 240, round(155 / spacing[2]))
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij")
    brain = (x**2 / 0.5 + y**2 / 0.6 + z**2 / 0.7) < 1
    paths = {}
    for modality in ("t1ce", "t2", "flair"):
        volume = (brain * (100 + 20 * rng.standard_normal(shape))).astype(np.float32)
        paths[modality] = Path(directory) / f"synthetic_{modality}.nii.gz"
        nib.save(nib.Nifti1Image(volume, np.diag([*spacing, 1.0])), str(paths[modality]))
    return load_case("synthetic", "synthetic", paths)


class ThickSliceTests(unittest.TestCase):
    def test_slice_mask_marks_every_slice_at_1_mm(self):
        meta = {"original_shape": [240, 240, 155], "resampled_shape": [240, 240, 155],
                "padded_shape": [240, 240, 155], "bbox": [[0, 240], [0, 240], [10, 140]]}
        acquired = acquired_axial_slices(meta)
        self.assertEqual(acquired.shape, (130,))
        self.assertTrue(acquired.all())

    def test_slice_mask_marks_acquired_slices_of_a_5_mm_scan(self):
        meta = {"original_shape": [240, 240, 31], "resampled_shape": [240, 240, 155],
                "padded_shape": [240, 240, 155], "bbox": [[0, 240], [0, 240], [0, 155]]}
        acquired = acquired_axial_slices(meta)
        kept = np.flatnonzero(acquired)
        self.assertEqual(len(kept), 31)
        self.assertEqual((kept[0], kept[-1]), (0, 154))
        self.assertTrue(set(np.diff(kept).tolist()) <= {5, 6})

    def test_thick_slice_upload_recommends_k1(self):
        for z_spacing, expected in ((1.0, DEFAULT_MODEL_ID), (5.0, THICK_SLICE_MODEL_ID)):
            with self.subTest(z_spacing=z_spacing):
                image = nib.Nifti1Image(np.ones((8, 8, 4), dtype=np.float32), np.diag([1.0, 1.0, z_spacing, 1.0]))
                volumes = {modality: np.asarray(image.dataobj) for modality in ("t1ce", "t2", "flair")}
                case = CaseData("c", "c", {}, volumes, {modality: image for modality in volumes})
                self.assertEqual(preview_with_recommendation(case)["recommended_model_id"], expected)


@unittest.skipUnless(A_CHECKPOINT.exists() and K1_CHECKPOINT.exists(), "Missing the A/K1 Studio checkpoints")
@unittest.skipUnless(torch.cuda.is_available() or os.environ.get("RUN_SLOW"),
                     "~1 min per model on CPU; runs on GPU or with RUN_SLOW=1")
class BBoxInferenceTests(unittest.TestCase):
    def test_a_and_k1_return_native_space_labels_inside_the_brain(self):
        for spacing, model_id, channels in (((1.0, 1.0, 1.0), "latupnet-a", 3), ((1.0, 1.0, 5.0), "latupnet-k1", 4)):
            with self.subTest(model_id=model_id), tempfile.TemporaryDirectory() as directory:
                case = synthetic_case(directory, spacing)
                result = model_services[model_id].diagnose(case)

                self.assertEqual(result["model_id"], model_id)
                self.assertEqual(result["model_input_channels"], channels)
                self.assertEqual(case.prediction.shape, case.shape)
                self.assertTrue(set(np.unique(case.prediction).tolist()) <= {0, 1, 2, 4})
                self.assertFalse(case.prediction[~case.brain_mask].any())
                saved = nib.load(str(case.prediction_path))
                np.testing.assert_allclose(saved.affine, case.images["t1ce"].affine)
                np.testing.assert_array_equal(np.asarray(saved.dataobj), case.prediction)


class ModelRegistryTests(unittest.TestCase):
    def tearDown(self):
        with cases_lock:
            cases.pop("model-routing", None)

    def test_status_lists_a_k1_and_legacy_model_with_a_as_default(self):
        payload = status()
        models = {model["id"]: model for model in payload["models"]}

        self.assertEqual(DEFAULT_MODEL_ID, "latupnet-a")
        self.assertEqual(payload["default_model_id"], "latupnet-a")
        self.assertEqual(list(MODEL_SPECS), ["latupnet-a", "latupnet-k1", "latup-net-wavelet"])
        for model_id in MODEL_SPECS:
            self.assertEqual(models[model_id]["ready"], MODEL_SPECS[model_id]["checkpoint"].exists())

    def test_diagnose_routes_case_to_requested_model(self):
        case = SimpleNamespace(case_id="model-routing")
        register_case(case)
        expected = {"model_id": "latupnet-k1", "model_name": "LATUPNet K1 (lát dày)"}

        with patch.object(model_services["latupnet-k1"], "diagnose", return_value=expected) as mocked:
            result = diagnose(case.case_id, model_id="latupnet-k1")

        self.assertEqual(result, expected)
        mocked.assert_called_once_with(case)

    def test_diagnose_rejects_unknown_model(self):
        case = SimpleNamespace(case_id="model-routing")
        register_case(case)

        with self.assertRaises(HTTPException) as captured:
            diagnose(case.case_id, model_id="unknown")

        self.assertEqual(captured.exception.status_code, 400)


class FrontendContractTests(unittest.TestCase):
    def test_model_picker_ids_and_api_query_are_wired(self):
        html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        javascript = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        collector = IdCollector()
        collector.feed(html)
        html_ids = set(collector.ids)
        static_js_ids = set(re.findall(r'\$\("([^"]+)"\)', javascript))

        self.assertEqual(len(collector.ids), len(html_ids), "HTML contains duplicate IDs")
        self.assertFalse(static_js_ids - html_ids, "JavaScript references missing HTML IDs")
        self.assertIn("modelPickerButton", html_ids)
        self.assertIn("modelMenu", html_ids)
        self.assertIn("resultModelName", html_ids)
        self.assertIn("diagnose?model_id=", javascript)

    def test_viewer_releases_meshes_before_inference_and_recovers_context(self):
        javascript = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        three_module = (
            ROOT / "webapp" / "static" / "vendor" / "three.module.js"
        ).read_text(encoding="utf-8")

        self.assertIn("state.viewer?.suspend", javascript)
        self.assertIn("replaceViewerCanvas", javascript)
        self.assertIn("preserveDrawingBuffer: false", javascript)
        self.assertIn("format !== null && format.precision > 0", three_module)


@unittest.skipUnless(TRAINING_NOTEBOOK.exists(), "Missing current training notebook")
class NotebookContractTests(unittest.TestCase):
    def test_runtime_contract_is_grounded_in_current_wavelet_notebook(self):
        notebook = json.loads(TRAINING_NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )
        required_fragments = (
            "USE_PERCENTILE_CLIP = True",
            "P_LOW, P_HIGH = 1.0, 99.0",
            'WAVELET_NAME = "sym8"',
            "WAVELET_LEVEL = 2",
            'WAVELET_MODE = "symmetric"',
            "INPUT_CHANNELS = NUM_MRI_CHANNELS + NUM_WAVELET_CHANNELS",
            "NUM_CLASSES = 3",
            '"output_representation": "WT_TC_ET_regions"',
            '"output_activation": "sigmoid"',
            "pred_tc = pred_tc | pred_et",
            "pred_wt = pred_wt | pred_tc",
        )

        for fragment in required_fragments:
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, source)


@unittest.skipUnless(CHECKPOINT.exists() and SAMPLE_DIR.is_dir(), "Missing regression assets")
class CheckpointRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = {
            modality: next(SAMPLE_DIR.glob(f"*_{modality}.nii*"))
            for modality in ("t1ce", "t2", "flair")
        }
        cls.case = load_case("regression", "BraTS20_Validation_031", paths)
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.case.paths["t1ce"] = Path(cls.temp_dir.name) / paths["t1ce"].name
        cls.result = ModelService(
            CHECKPOINT,
            model_id="latup-net-wavelet",
            model_name="Latup-net-wavelet",
        ).diagnose(cls.case)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_model_prediction_is_nonempty_and_inside_brain(self):
        self.assertEqual(self.result["model_id"], "latup-net-wavelet")
        self.assertEqual(self.result["model_name"], "Latup-net-wavelet")
        self.assertGreater(self.result["tumor_voxels"], 0)
        self.assertGreater(self.result["tumor_volume_ml"], 0)
        self.assertEqual(self.result["outside_brain_voxels"], 0)

    def test_output_nifti_preserves_native_geometry_and_labels(self):
        output = nib.load(str(self.case.prediction_path))
        reference = self.case.images["t1ce"]
        prediction = output.get_fdata().astype(np.uint8)

        self.assertEqual(output.shape, reference.shape)
        np.testing.assert_allclose(output.affine, reference.affine)
        np.testing.assert_allclose(output.header.get_zooms()[:3], reference.header.get_zooms()[:3])
        self.assertEqual(set(np.unique(prediction).tolist()), {0, 1, 2, 4})
        self.assertFalse(np.any(prediction[~self.case.brain_mask]))

    def test_three_default_result_slices_are_valid_png_images(self):
        for axis, data in self.result["default_slices"].items():
            self.assertEqual(data["axis"], axis)
            refreshed = build_result_slice(self.case, axis, data["index"])
            raw = base64.b64decode(refreshed["image"].split(",", 1)[1])
            image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            self.assertGreater(image.shape[0], 0)
            self.assertGreater(image.shape[1], 0)
            self.assertGreater(int(image.max()), int(image.min()))


if __name__ == "__main__":
    unittest.main()
