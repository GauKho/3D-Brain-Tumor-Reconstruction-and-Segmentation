"""End-to-end conversion of one BraTS case to nine model channels."""

import numpy as np

from .config import PreprocessingConfig
from .transforms import (
    center_crop_pad_3d,
    check_same_geometry,
    load_nifti,
    normalize_in_brain,
    resample_volume,
    wavelet_energy_maps,
)


def _load_resampled(case, require_mask, config):
    arrays, images = {}, {}
    for modality in config.modalities:
        arrays[modality], images[modality] = load_nifti(case[modality])
    if require_mask:
        segmentation, images["seg"] = load_nifti(case["seg"])
    else:
        segmentation = None
    check_same_geometry(images, case["case_id"])
    reference = images[config.modalities[0]]
    spacing = tuple(float(x) for x in reference.header.get_zooms()[:3])
    arrays = {name: resample_volume(array, spacing, config.target_spacing, order=1) for name, array in arrays.items()}
    if segmentation is not None:
        segmentation = resample_volume(segmentation, spacing, config.target_spacing, order=0)
    return arrays, segmentation, reference, spacing


def _clean_labels(segmentation):
    segmentation = np.rint(segmentation).astype(np.int64)
    segmentation[~np.isin(segmentation, [0, 1, 2, 4])] = 0
    return segmentation


def _model_channels(volumes, config):
    """Brain mask, normalization and wavelet maps on volumes of any (equal) shape."""
    brain_mask = np.logical_or.reduce([array > 0 for array in volumes.values()])
    normalized = {name: normalize_in_brain(array, brain_mask, config) for name, array in volumes.items()}
    t1ce, t2, flair = (normalized[name] for name in ("t1ce", "t2", "flair"))
    wavelet_channels = []
    for source in (t1ce, t1ce - flair, t2 - t1ce):
        wavelet_channels.extend(wavelet_energy_maps(source, brain_mask, config))
    image = np.stack([t1ce, t2, flair, *wavelet_channels]).astype(np.float32)
    image[:, ~brain_mask] = 0
    return image, brain_mask, flair


def preprocess_case(case, require_mask=True, config=None):
    config = config or PreprocessingConfig()
    arrays, segmentation, reference, spacing = _load_resampled(case, require_mask, config)
    cropped = {modality: center_crop_pad_3d(array, config.patch_size) for modality, array in arrays.items()}
    if segmentation is not None:
        segmentation = _clean_labels(center_crop_pad_3d(segmentation, config.patch_size))
    image, brain_mask, flair = _model_channels(cropped, config)
    if image.shape != (config.input_channels, *config.patch_size):
        raise RuntimeError(f"{case['case_id']}: invalid image shape {image.shape}")
    return {
        "case_id": case["case_id"], "image": image, "mask": segmentation,
        "flair": flair, "brain_mask": brain_mask, "affine": reference.affine,
        "spacing": spacing, "original_shape": reference.shape[:3],
    }


def brain_bbox(brain_mask, min_size):
    """Bounding box of the brain, grown (centred, inside the volume) to at least min_size per axis."""
    box = []
    for axis, size in enumerate(min_size):
        length = brain_mask.shape[axis]
        if length < size:
            raise ValueError(f"volume axis {axis} has {length} voxels, smaller than the patch ({size}); pad it first")
        present = np.flatnonzero(brain_mask.any(axis=tuple(i for i in range(3) if i != axis)))
        low, high = (int(present[0]), int(present[-1]) + 1) if present.size else (0, length)
        if high - low < size:
            low = min(max(0, low - (size - (high - low)) // 2), length - size)
            high = low + size
        box.append((low, high))
    return box


def preprocess_case_bbox(case, require_mask=True, config=None, transform=None):
    """Nine channels over the brain bounding box (no centre crop), for patch training and sliding-window inference.

    meta maps the box back to native space: paste into `padded_shape`, cut to `resampled_shape`,
    then resample to `original_shape`.
    transform (e.g. sparse-slice simulation) is applied to each resampled image, never to the labels,
    before anything else sees the images.
    """
    config = config or PreprocessingConfig()
    arrays, segmentation, reference, spacing = _load_resampled(case, require_mask, config)
    if transform is not None:
        arrays = {name: transform(array) for name, array in arrays.items()}
    resampled_shape = next(iter(arrays.values())).shape
    pad = [(0, max(0, p - s)) for p, s in zip(config.patch_size, resampled_shape)]
    arrays = {name: np.pad(array, pad) for name, array in arrays.items()}
    box = brain_bbox(np.logical_or.reduce([array > 0 for array in arrays.values()]), config.patch_size)
    region = tuple(slice(low, high) for low, high in box)
    image, brain_mask, _ = _model_channels({name: array[region] for name, array in arrays.items()}, config)
    if segmentation is not None:
        segmentation = _clean_labels(np.pad(segmentation, pad)[region])
    meta = {
        "case_id": case["case_id"], "bbox": box, "padded_shape": list(next(iter(arrays.values())).shape),
        "resampled_shape": list(resampled_shape), "original_shape": list(reference.shape[:3]),
        "spacing": list(spacing),
    }
    return image, segmentation, brain_mask, meta
