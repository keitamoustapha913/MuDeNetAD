"""Rank local attachment directions from confident normal length pairs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .paired_extent import aligned, lengths


def sample(image, points, radius, angles, *, compact=True):
    """Sample near the attachment for ranking, then along a full candidate."""
    angle = np.deg2rad(angles)
    axes = np.stack([np.cos(angle), np.sin(angle)], -1).astype("f")
    sides = axes[..., ::-1] * [1, -1]
    y, x = np.mgrid[-24:25:3, -18:72:3] if compact else np.mgrid[-24:25, -10:201:2]
    grid = points[:, None, None, None, :2] + (
        axes[:, :, None, None] * x[..., None] + sides[:, :, None, None] * y[..., None]
    ) * (radius / 20)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    coords = grid.reshape(-1, grid.shape[-2], 2).astype("f")
    view = cv.remap(gray, coords, None, cv.INTER_LINEAR).reshape(grid.shape[:-1])
    return view, grid


def candidates(image, points, radius):
    angles = np.broadcast_to(np.arange(0, 360, 3), (2, 120))
    return sample(image, points, radius, angles)[0]


def examples(images, inventory, extent):
    """The earlier estimator supplies targets only for confident intact pairs."""
    samples, angles = [], []
    for image in images:
        points, scores = inventory.model.locate(image)
        if scores[1] < inventory.threshold:
            continue
        views, grid = aligned(image, points[:2], inventory.radius)
        observed = lengths(extent.net, views[None])[0]
        if np.max(abs(np.sort(observed) - extent.expected)) > extent.tolerance:
            continue
        delta = grid[:, 24, 35] - grid[:, 24, 5]
        angles.append(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) % 360)
        samples.append(candidates(image, points[:2], inventory.radius))
    return samples, angles


def fit(samples, angles, seed, steps=400):
    x = (
        torch.tensor(np.stack(samples).reshape(-1, 120, 17, 30), dtype=torch.float32)
        / 128
        - 1
    )
    a = torch.tensor(np.stack(angles).flatten(), dtype=torch.float32)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 3 * 4, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        ids = torch.randint(len(x), (32,))
        # Include the reversed direction and close alternatives in every batch.
        offsets = torch.randint(-60, 60, (32, 24))
        offsets[:, 0] = 0
        offsets[:, 1] = 60
        offsets[:, 2:8] = torch.randint(-7, 8, (32, 6))
        indices = (a[ids, None] / 3).round().long() + offsets
        batch = x[ids[:, None], indices % 120]
        if step % 2:
            batch = batch.flip(2)
        batch += torch.randn(32, 1, 1, 1) * 0.07
        delta = (indices * 3 - a[ids, None] + 180) % 360 - 180
        target = torch.softmax(-0.5 * (delta / 4) ** 2, 1)
        output = net(batch.reshape(-1, 1, 17, 30)).reshape(32, -1)
        loss = F.cross_entropy(output, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def direction(logits):
    """Interpolate scores near the best angle, including across zero degrees."""
    peak = logits.argmax(1)
    dist = (torch.arange(120) * 3 - peak[:, None] * 3 + 180) % 360 - 180
    weights = torch.softmax(logits.masked_fill(abs(dist) > 12, -torch.inf), 1)
    return peak * 3 + (dist * weights).sum(1)


@dataclass
class PairedDirection:
    net: nn.Module
    floor: float
    training_pairs: int

    @torch.no_grad()
    def estimate(self, image, points, radius):
        views = candidates(image, points, radius)
        x = torch.tensor(views.reshape(-1, 1, 17, 30), dtype=torch.float32) / 128 - 1
        logits = self.net(x).reshape(2, 120)
        return direction(logits).numpy(), float(logits.amax(1).min())

    @classmethod
    def learn(cls, pair, train, validation, seed):
        if pair is None or pair.extent is None or not len(validation):
            return None
        inventory = pair.inventory
        samples, angles = examples(train, inventory, pair.extent)
        if len(samples) < 8:
            return None
        with torch.random.fork_rng(devices=[]):
            net = fit(samples, angles, seed)
        detector = cls(net, 0.0, len(samples))
        detector.floor = min(
            detector.estimate(im, inventory.model.locate(im)[0][:2], inventory.radius)[
                1
            ]
            for im in validation
        )
        return detector

    def repair(self, image, pair, events):
        """Reconsider which part needs repair without moving an agreed repair."""
        if events not in ([], ["boundary"], ["paired_appearance"]):
            return None
        inventory = pair.inventory
        extent = pair.extent
        points = inventory.model.locate(image)[0][:2]
        theta, confidence = self.estimate(image, points, inventory.radius)
        if confidence < self.floor:
            return None
        views, grid = sample(
            image, points, inventory.radius, theta[:, None], compact=False
        )
        views, grid = views[:, 0], grid[:, 0]
        observed = lengths(extent.net, views[None])[0]
        repairs = extent.intervals(observed)
        if not repairs:
            return None
        if events == ["paired_appearance"]:
            previous, _ = aligned(image, points, inventory.radius)
            old = extent.intervals(lengths(extent.net, previous[None])[0])
            if [(i, end) for i, _, end in repairs] == [(i, end) for i, _, end in old]:
                return None
        return extent.project(
            image.shape[:2], views, grid, observed, repairs, correct=pair.correct_axis
        )
