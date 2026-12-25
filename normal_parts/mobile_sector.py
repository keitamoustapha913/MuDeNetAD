"""Learn missing arcs of mobile components from artificially erased normal views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def radial_views(image, points, radius):
    theta = np.arange(128) * 2 * np.pi / 128
    offsets = np.arange(10, 28) * (radius * 0.06)
    axes = np.stack([np.cos(theta), np.sin(theta)], 1)
    grid = (
        points[:, None, None, :2]
        + axes[None, :, None, :] * offsets[None, None, :, None]
    )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    sampled = cv.remap(
        gray, grid.astype("f").reshape(-1, len(offsets), 2), None, cv.INTER_LINEAR
    )
    return sampled.reshape(len(points), 128, len(offsets)).astype("f")


def longest_gap(low):
    """Measure the longest continuous interval, including across angle zero."""
    repeated = np.tile(low, 2)
    return min(
        len(low), int(np.diff(np.flatnonzero(np.r_[True, ~repeated, True])).max() - 1)
    )


def corrupt(data):
    """Simulate missing material with smooth background and retain clean examples."""
    pos = torch.randint(128, (len(data), 1))
    width = torch.randint(4, 84, (len(data), 1))
    width[::4] = 0
    hidden = ((torch.arange(128) - pos) % 128 < width).float()
    bg = (
        data[:, :2].mean(1, keepdim=True) * 0.3
        + torch.rand(len(data), 1, 1) * 0.52
        - 0.77
    ).clip(-1, 0)
    alpha = hidden[:, None] * (0.85 + 0.15 * torch.rand(len(data), 1, 1))
    return data * (1 - alpha) + alpha * (bg + torch.randn_like(data) * 0.04), hidden


def train(z, seed, steps=400):
    torch.manual_seed(seed)
    layers = []
    for i, j, d in [(18, 24, 1), (24, 24, 2), (24, 16, 4), (16, 16, 1)]:
        layers.extend(
            [
                nn.Conv1d(i, j, 3, padding=d, dilation=d, padding_mode="circular"),
                nn.SiLU(),
            ]
        )
    net = nn.Sequential(*layers, nn.Conv1d(16, 1, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    data = torch.from_numpy(z.reshape(-1, 128, 18)).transpose(1, 2) / 128 - 1
    for i in range(steps):
        batch = data[torch.randint(len(data), (32,))]
        if i % 2:
            batch = batch.flip(-1)
        x, target = corrupt(batch)
        loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def probabilities(net, z):
    x = torch.from_numpy(z.reshape(-1, 128, 18)).transpose(1, 2) / 128 - 1
    return torch.cat([net(t)[:, 0].sigmoid() for t in x.split(128)]).numpy()


def project(shape, point, angles, bounds):
    y, x = np.mgrid[: shape[0], : shape[1]]
    dx = x - point[0]
    dy = y - point[1]
    index = np.rint(np.arctan2(dy, dx) * len(angles) / (2 * np.pi)).astype("i") % len(
        angles
    )
    r = np.hypot(dx, dy)
    return angles[index] & (r >= bounds[0]) & (r <= bounds[1])


@dataclass
class MobileSector:
    net: nn.Module
    radius: float
    bounds: tuple
    contrast: float
    gap_limit: int
    mass_limit: float

    @classmethod
    def learn(cls, mobile, images, validation, seed):
        def collect(rows):
            return np.stack(
                [radial_views(im, mobile.locate(im)[:-1], mobile.radius) for im in rows]
            )

        z = collect(images)
        median = np.median(z, axis=(0, 1, 2))
        band = np.flatnonzero(median > (median.min() + median.max()) / 2)
        if (
            not len(band)
            or band[0] == 0
            or band[-1] == len(median) - 1
            or np.any(np.diff(band) > 1)
        ):
            return None
        bounds = tuple(
            float((idx + 10) * mobile.radius * 0.06)
            for idx in (band[0] - 1, band[-1] + 1)
        )
        contrast = float(np.quantile(np.ptp(z, axis=-1), 0.0001))
        net = train(z, seed)
        normal = (z, collect(validation))
        gap_limit = max(
            longest_gap(row < contrast)
            for rows in normal
            for row in np.ptp(rows, axis=-1).reshape(-1, 128)
        )
        mass_limit = max(
            float(probabilities(net, rows).sum(1).max()) for rows in normal
        )
        return cls(net, mobile.radius, bounds, contrast, gap_limit, mass_limit)

    def predict(self, image, points, *, check_rank=True, check_contrast=True):
        z = radial_views(image, points, self.radius)
        prob = probabilities(self.net, z)
        mass = prob.sum(1)
        j = mass.argmax()
        if mass[j] <= self.mass_limit or (check_rank and j != points[:, 2].argmin()):
            return None
        angles = prob[j] > 0.5
        low = np.ptp(z[j], axis=1) < self.contrast
        if check_contrast and longest_gap(low & angles) <= self.gap_limit:
            return None
        mask = project(image.shape[:2], points[j], angles, self.bounds)
        return mask if mask.any() else None
