"""Sparse-slice simulation for the phase-2 benchmark: keep every k-th axial slice, then interpolate back to 1 mm.

Applied right after loading (before brain mask, normalisation and wavelets), so every later step only sees
information from the kept slices. Axial = the last array axis (BraTS NIfTI is 240 x 240 x 155, z last), with or without a leading channel axis.
"""

import numpy as np

SPARSE_K = (1, 2, 3, 5, 8)  # slice spacings of the benchmark; K0 trains on a random one per sample


def kept_slices(depth, k, offset):
    """Indices of the acquired axial slices: offset, offset + k, ..."""
    if not 0 <= offset < k:
        raise ValueError(f"offset must be in [0, {k}), got {offset}")
    return np.arange(offset, depth, k)


def sparse_slices(volume, k, offset, thick=False):
    """Volume as if only every k-th axial slice were acquired, linearly interpolated back to the full z grid.

    thick=True makes each acquired slice the mean of the k-voxel slab it covers (a box slice profile), as in a
    k mm thick slice; thick=False samples the slice itself. Slices outside the first/last kept slice copy it.
    """
    volume = np.asarray(volume)
    depth = volume.shape[-1]
    kept = kept_slices(depth, k, offset)
    if thick and k > 1:
        lows, highs = np.maximum(kept - (k - 1) // 2, 0), np.minimum(kept + k // 2 + 1, depth)
        samples = np.stack([volume[..., lo:hi].mean(axis=-1) for lo, hi in zip(lows, highs)], axis=-1)
    else:
        samples = volume[..., kept]
    if len(kept) == 1:
        return np.repeat(samples, depth, axis=-1).astype(volume.dtype)
    z = np.arange(depth)
    left = np.clip(np.searchsorted(kept, z, side="right") - 1, 0, len(kept) - 2)
    weight = np.clip((z - kept[left]) / (kept[left + 1] - kept[left]), 0.0, 1.0)
    out = samples[..., left] * (1 - weight) + samples[..., left + 1] * weight
    return out.astype(volume.dtype)


def distance_to_kept(depth, kept):
    """Distance in slices from every axial position to its nearest acquired slice."""
    return np.abs(np.arange(depth)[:, None] - np.asarray(kept)[None, :]).min(axis=1)


def model_input(image, in_channels, acquired=None):
    """Model input from a [C, X, Y, Z] image ordered T1ce, T2, FLAIR, wavelet maps...

    A 4-channel model (K0) gets T1ce, T2, FLAIR plus a slice-mask channel that is 1 on acquired axial slices
    (acquired: bool per z of the image; None = every slice acquired); any other model its first in_channels.
    """
    if in_channels != 4:
        return image[:in_channels]
    image = np.asarray(image[:3])
    acquired = np.ones(image.shape[-1], dtype=bool) if acquired is None else np.asarray(acquired, dtype=bool)
    mask = np.broadcast_to(acquired.astype(image.dtype), image.shape[1:])
    return np.concatenate([image, mask[None]])
