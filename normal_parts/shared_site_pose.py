"""Simulate changes in component alignment caused by missing material."""

import torch
from torch.nn import functional as F


def pose(x, rotate=True):
    """Sample about the surviving centroid and optionally its principal axis."""
    n, h, w = x.shape
    if h != w:
        raise ValueError("Expected square crops")
    axis = torch.arange(h, dtype=x.dtype, device=x.device) - (h - 1) / 2
    mass = x.sum((1, 2)).clamp_min(1e-6)
    cx = (x.sum(1) * axis).sum(1) / mass
    cy = (x.sum(2) * axis).sum(1) / mass
    theta = x.new_zeros(n, 2, 3)
    if rotate:
        dx = axis[None, None, :] - cx[:, None, None]
        dy = axis[None, :, None] - cy[:, None, None]
        angle = 0.5 * torch.atan2(
            (2 * x * dx * dy).sum((1, 2)), (x * (dx.square() - dy.square())).sum((1, 2))
        )
        theta[:, 0, 0] = theta[:, 1, 1] = angle.cos()
        theta[:, 1, 0] = angle.sin()
        theta[:, 0, 1] = -angle.sin()
    else:
        theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 2] = cx * 2 / w
    theta[:, 1, 2] = cy * 2 / h
    return theta


def realign(observed, target, rotate=True):
    grid = F.affine_grid(
        pose(observed, rotate),
        (len(observed), 2, *observed.shape[1:]),
        align_corners=False,
    )
    pair = F.grid_sample(torch.stack([observed, target], 1), grid, align_corners=False)
    return pair[:, 0].contiguous(), pair[:, 1].contiguous()
