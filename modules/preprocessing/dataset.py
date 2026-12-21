"""PyTorch datasets around the wavelet preprocessing pipeline."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

from .config import PreprocessingConfig
from .pipeline import preprocess_case, preprocess_case_bbox
from .sparse import kept_slices, model_input, sparse_slices


class BraTSWaveletDataset(Dataset):
    def __init__(self, cases, augment=False, config=None):
        self.cases = list(cases)
        self.augment = augment
        self.config = config or PreprocessingConfig()

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        item = preprocess_case(self.cases[index], require_mask=True, config=self.config)
        image, mask = item["image"], item["mask"]
        if self.augment:
            for axis in range(3):
                if np.random.random() < 0.5:
                    image = np.flip(image, axis=axis + 1)
                    mask = np.flip(mask, axis=axis)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).long(),
            "case_id": item["case_id"],
            "spacing": torch.tensor(item["spacing"], dtype=torch.float32),
        }


EMPTY_REGION_SDF = 255.0  # "infinitely" outside: no surface anywhere in the volume


def region_sdf(labels):
    """Signed distance in voxels of WT, TC, ET from BraTS labels: negative inside, +/-1 at the voxels next to the surface."""
    sdf = np.empty((3, *labels.shape), dtype=np.float32)
    for index, region in enumerate((labels > 0, np.isin(labels, (1, 4)), labels == 4)):
        if not region.any():
            sdf[index] = EMPTY_REGION_SDF
        elif region.all():
            sdf[index] = -EMPTY_REGION_SDF
        else:
            sdf[index] = distance_transform_edt(~region) - distance_transform_edt(region)
    return sdf


def _cache_paths(cache_dir, case_id):
    base = Path(cache_dir) / case_id
    names = ("image.npy", "mask.npy", "brain.npy", "sdf.npy", "meta.json")
    return {name: Path(f"{base}_{name}") for name in names}


def cache_case(case, cache_dir, config=None):
    """Preprocess one case over its brain bounding box and store it (fp16 image) unless already cached."""
    paths = _cache_paths(cache_dir, case["case_id"])
    if paths["meta.json"].exists():  # written last, so its presence means the case is complete
        return paths
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    image, mask, brain, meta = preprocess_case_bbox(case, require_mask=True, config=config)
    for name, array in (("image.npy", image.astype(np.float16)), ("mask.npy", mask.astype(np.uint8)),
                        ("brain.npy", brain), ("sdf.npy", region_sdf(mask).astype(np.float16))):
        tmp = paths[name].with_name(paths[name].name + f".{os.getpid()}.tmp")
        with tmp.open("wb") as handle:
            np.save(handle, array)
        os.replace(tmp, paths[name])
    tmp = paths["meta.json"].with_name(paths["meta.json"].name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, paths["meta.json"])
    return paths


def load_cached_case(case_id, cache_dir):
    """Memory-mapped (image fp16 [C, D, H, W], mask uint8, brain bool, meta) of a cached case."""
    paths = _cache_paths(cache_dir, case_id)
    return (np.load(paths["image.npy"], mmap_mode="r"), np.load(paths["mask.npy"], mmap_mode="r"),
            np.load(paths["brain.npy"], mmap_mode="r"), json.loads(paths["meta.json"].read_text()))


def load_cached_sdf(case_id, cache_dir):
    """Memory-mapped ground-truth SDF fp16 [3, D, H, W] (WT, TC, ET; voxels, unclipped)."""
    return np.load(_cache_paths(cache_dir, case_id)["sdf.npy"], mmap_mode="r")


def sample_patch_start(mask, patch_size, rng, foreground_prob):
    """Random patch corner; with probability foreground_prob the patch is centred on a random tumor voxel."""
    shape = np.asarray(mask.shape)
    patch = np.asarray(patch_size)
    if rng.random() < foreground_prob:
        tumor = np.argwhere(np.asarray(mask) > 0)
        if len(tumor):
            centre = tumor[rng.integers(len(tumor))]
            return np.clip(centre - patch // 2, 0, shape - patch)
    return np.array([rng.integers(0, s - p + 1) for s, p in zip(shape, patch)])


class BraTSPatchDataset(Dataset):
    """Random 128^3 patches from cached brain-bbox volumes (nnU-Net style foreground oversampling)."""

    def __init__(self, case_ids, cache_dir, patch_size=(128, 128, 128), foreground_prob=1 / 3, augment=True, sparse_k=None,
                 in_channels=4):
        self.case_ids = list(case_ids)
        self.cache_dir = cache_dir
        self.patch_size = tuple(patch_size)
        self.foreground_prob = foreground_prob
        self.augment = augment
        self.sparse_k = sparse_k  # K0: sparsify T1ce/T2/FLAIR with a random k from this list
        self.in_channels = in_channels  # with sparse_k: 4 adds the slice mask (K0/K1), 3 does not (A-aug)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, index):
        image, mask, _, _ = load_cached_case(self.case_ids[index], self.cache_dir)
        # torch's RNG is seeded per DataLoader worker; NumPy's global RNG is not.
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        start = sample_patch_start(mask, self.patch_size, rng, self.foreground_prob)
        region = tuple(slice(int(s), int(s) + p) for s, p in zip(start, self.patch_size))
        if self.sparse_k:
            # sparsify the full z extent (not the patch) so patch edges see the same interpolation as inference
            # shortcut: the cache was normalised on full volumes, inference normalises after dropping slices;
            # renormalise on acquired slices here if K0 turns out to depend on it
            k = int(rng.choice(self.sparse_k))
            offset, thick = int(rng.integers(k)), bool(rng.random() < 0.5)
            column = np.asarray(image[:3, region[0], region[1]], dtype=np.float32)
            column = sparse_slices(column, k, offset, thick=thick)
            acquired = np.isin(np.arange(column.shape[-1]), kept_slices(column.shape[-1], k, offset))
            image = model_input(column[..., region[2]], self.in_channels, acquired[region[2]])
        else:
            image = np.asarray(image[(slice(None), *region)], dtype=np.float32)
        mask = np.asarray(mask[region], dtype=np.int64)
        sdf = np.asarray(load_cached_sdf(self.case_ids[index], self.cache_dir)[(slice(None), *region)], dtype=np.float32)
        if self.augment:
            for axis in range(3):
                if rng.random() < 0.5:
                    image = np.flip(image, axis=axis + 1)
                    mask = np.flip(mask, axis=axis)
                    sdf = np.flip(sdf, axis=axis + 1)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)),
            "sdf": torch.from_numpy(np.ascontiguousarray(sdf)),
        }
