"""Losses for nested BraTS regions."""

import torch
import torch.nn as nn


def brats_labels_to_regions(target: torch.Tensor) -> torch.Tensor:
    """Convert BraTS labels {0, 1, 2, 4} to channels [WT, TC, ET]."""
    return torch.stack(
        [target > 0, (target == 1) | (target == 4), target == 4], dim=1
    ).float()


class WeightedRegionDiceLoss(nn.Module):
    def __init__(self, epsilon=1e-5, et_weight_multiplier=1.0):
        super().__init__()
        weights = torch.tensor([4.51, 5.37, 6.12 * et_weight_multiplier], dtype=torch.float32)
        self.register_buffer("region_weights", weights / weights.sum())
        self.epsilon = epsilon

    def forward(self, logits: torch.Tensor, target_labels: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 5 or logits.shape[1] != 3:
            raise ValueError(f"Expected logits (B, 3, D, H, W), got {tuple(logits.shape)}")
        pred = torch.sigmoid(logits)
        target = brats_labels_to_regions(target_labels).to(device=logits.device, dtype=logits.dtype)
        dims = tuple(range(2, pred.ndim))
        intersection = (pred * target).sum(dim=dims)
        denominator = pred.sum(dim=dims) + target.sum(dim=dims)
        loss = 1.0 - (2.0 * intersection + self.epsilon) / (denominator + self.epsilon)
        return (self.region_weights.to(logits.dtype) * loss.mean(dim=0)).sum()


def sdf_l1_loss(pred_sdf, gt_sdf, clip, boundary_weight=0.0, sigma=2.0):
    """L1 between predicted and clipped ground-truth SDF, both divided by clip (so ~[0, 1] like Dice).

    boundary_weight > 0 up-weights voxels near the surface: w = 1 + boundary_weight * exp(-|gt| / sigma).
    This is the dense-voxel version of OSS-Net's near-boundary point sampling (proposal, phase 1 step 3).
    """
    gt = gt_sdf.clamp(-clip, clip)
    weights = 1.0 + boundary_weight * torch.exp(-gt.abs() / sigma)
    return (weights * (pred_sdf - gt).abs()).sum() / (weights.sum() * clip)


def eikonal_loss(pred_sdf, gt_sdf, clip):
    """Mean (|grad f| - 1)^2 by central differences (voxel units), where the clipped GT is a true distance.

    The band uses the GT (|gt| < clip - 1): beyond it the clipped target is flat, so asking |grad f| = 1
    there would fight the L1 term.
    """
    f = pred_sdf
    gx = (f[:, :, 2:, 1:-1, 1:-1] - f[:, :, :-2, 1:-1, 1:-1]) / 2
    gy = (f[:, :, 1:-1, 2:, 1:-1] - f[:, :, 1:-1, :-2, 1:-1]) / 2
    gz = (f[:, :, 1:-1, 1:-1, 2:] - f[:, :, 1:-1, 1:-1, :-2]) / 2
    norm = torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2 + 1e-8)
    band = gt_sdf[:, :, 1:-1, 1:-1, 1:-1].abs() < clip - 1
    if not band.any():
        return pred_sdf.sum() * 0.0
    return ((norm - 1.0) ** 2)[band].mean()


def sdf_mask_consistency_loss(pred_sdf, mask_logits, kappa=3.0):
    """Dual-Task Consistency (Luo et al., AAAI 2021): L1 between smooth Heaviside of the SDF and mask probability."""
    return (torch.sigmoid(-kappa * pred_sdf) - torch.sigmoid(mask_logits)).abs().mean()


def boundary_loss(mask_logits, gt_sdf, clip):
    """Kervadec et al. boundary loss: mean(p * phi_gt), phi negative inside; phi clipped and divided by clip."""
    return (torch.sigmoid(mask_logits) * gt_sdf.clamp(-clip, clip) / clip).mean()


def slice_delta_loss(mask_logits, target_regions, eps=1e-5):
    """Error on the label change between adjacent axial slices (z = last axis), after InterFrameNet's delta loss.

    sum|dp - dt| / (sum|dp| + sum|dt|) per sample and region, dp/dt = z-differences of probability and target:
    in [0, 1], 0 when the predicted change matches, and normalised like soft Dice so rare change voxels count.
    """
    prob = torch.sigmoid(mask_logits.float())
    target = target_regions.float()
    dp, dt = prob[..., 1:] - prob[..., :-1], target[..., 1:] - target[..., :-1]
    dims = tuple(range(2, prob.dim()))
    error = (dp - dt).abs().sum(dims)
    return (error / (dp.abs().sum(dims) + dt.abs().sum(dims) + eps)).mean()


def slice_distance_weight(slice_mask, alpha):
    """Per-z loss weight 1 + alpha * d / d_max, d = distance to the nearest acquired axial slice in the patch.

    slice_mask: the K* slice-mask input channel [B, X, Y, Z] (1 on acquired slices). Returns [B, 1, 1, 1, Z];
    all ones for a full volume. shortcut: d is measured inside the patch, so slices near a patch edge whose nearest
    acquired slice lies outside get at most k too much distance; pass the full-volume mask if that ever matters.
    """
    acquired = slice_mask[:, 0, 0, :] > 0.5
    z = torch.arange(acquired.shape[-1], device=slice_mask.device, dtype=torch.float32)
    rows = []
    for row in acquired:
        kept = z[row]
        d = (z[:, None] - kept[None, :]).abs().min(dim=1).values if len(kept) else torch.zeros_like(z)
        rows.append(d / d.max().clamp(min=1.0))
    return (1 + alpha * torch.stack(rows))[:, None, None, None, :]
