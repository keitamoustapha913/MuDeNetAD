"""Recognize mismatches between a local surface and its wider surroundings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

RADII = (0, 3, 6, 9, 12, 16, 22, 30, 40, 50, 60)
SPLIT = 7


def rings(image, hits):
    """Measure color and variation around each peak without using its angle."""
    xy = np.array([frame[:2] for frame, _ in hits]).reshape(-1, 2)
    if not len(xy):
        return np.empty((0, len(RADII), 6), "f")
    angles = np.arange(48) * np.pi / 24
    offsets = np.array(RADII)[:, None, None] * np.stack(
        [np.cos(angles), np.sin(angles)], 1
    )
    grid = (xy[:, None, None] + offsets).astype("f")
    samples = cv.remap(
        image,
        grid.reshape(-1, len(angles), 2),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    ).reshape(len(xy), len(RADII), len(angles), 3)
    return np.concatenate(
        [samples.mean(2, dtype="f"), samples.std(2, dtype="f")], axis=2
    )


def pairs(batch):
    """Pair each inner profile with its own or another training example's exterior."""
    inner = batch[:, :SPLIT].flatten(1)
    outer = batch[:, SPLIT:].flatten(1)
    return torch.cat(
        [torch.cat([inner, inner]), torch.cat([outer, outer.roll(1, 0)])], 1
    )


def backdrop(features):
    return features[:, SPLIT : SPLIT + 2, :3].mean(1)


def contrast(features):
    delta = features[:, 0, :3] - backdrop(features)
    variation = features[:, SPLIT : SPLIT + 2, 3:].mean((1, 2))
    return np.linalg.norm(delta, axis=1) / (1 + variation)


def supported(area, hit):
    """Can the full potential output disk be inspected on this material?"""
    (x, y, _), patch = hit
    r = min(patch.shape[:2]) // 2
    h, w = area.shape
    if x < r or y < r or x + r >= w or y + r >= h:
        return False
    dy, dx = np.ogrid[-r : r + 1, -r : r + 1]
    crop = area[y - r : y + r + 1, x - r : x + r + 1]
    return bool(crop[dy * dy + dx * dx <= r * r].all())


def outline(image, hit, background):
    (x, y, _), patch = hit
    radius = min(patch.shape[:2]) // 2
    disk = np.zeros(image.shape[:2], "B")
    cv.circle(disk, (x, y), radius, 1, -1)
    center = image[y, x].astype("f")
    delta = background - center
    pixels = image[disk > 0] - center
    disk[disk > 0] = (pixels @ delta) < 0.5 * (delta @ delta)
    if not disk[y, x]:
        return disk.astype(bool)
    _, labels = cv.connectedComponents(disk)
    return labels == labels[y, x]


class SurfaceMask:
    def mask(self, image, hits, area, *, allow_partial=False):
        result = np.zeros_like(area, dtype=bool)
        if hits:
            f = rings(image, hits)
            for i in np.flatnonzero(self.accept(f)):
                if allow_partial or supported(area, hits[i]):
                    result |= outline(image, hits[i], backdrop(f)[i])
        return result & area


@dataclass
class SurfaceContext(SurfaceMask):
    net: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor
    limit: float

    @classmethod
    @torch.random.fork_rng(devices=[])
    def fit(cls, train, valid, seed, *, steps=800):
        if len(train) < 2 or not len(valid):
            return None
        torch.manual_seed(seed)
        x = torch.as_tensor(train, dtype=torch.float32)
        mean, scale = x.mean(0), x.std(0).clamp_min(1e-5)
        x = (x - mean) / scale
        net = nn.Sequential(
            nn.Linear(x.size(1) * x.size(2), 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (256,))]
            positive, negative = net(pairs(batch)).chunk(2)
            loss = (
                nn.functional.softplus(positive) + nn.functional.softplus(-negative)
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model = cls(net.eval(), mean, scale, 0.0)
        model.limit = 2 * max(0.0, float(model.scores(valid).max()))
        return model if model.limit > 0 else None

    @torch.no_grad()
    def logits(self, features):
        x = (torch.as_tensor(features) - self.mean) / self.scale
        return self.net(x.flatten(1)).flatten().numpy()

    def scores(self, features):
        return self.logits(features) * contrast(features)

    def accept(self, features):
        return self.scores(features) > self.limit


@dataclass
class ContextVote(SurfaceMask):
    """Vote on each candidate before drawing any pixels."""

    members: tuple

    @classmethod
    def fit(cls, train, valid, seed):
        if len(train) < 2 or not len(valid):
            return None
        models = tuple(
            SurfaceContext.fit(train, valid, seed + offset) for offset in range(5)
        )
        return cls(models) if sum(m is not None for m in models) >= 3 else None

    def accept(self, features):
        # A model without a positive calibration limit cannot cast a vote.
        votes = [m.accept(features) for m in self.members if m is not None]
        return np.sum(votes, axis=0) > len(self.members) // 2
