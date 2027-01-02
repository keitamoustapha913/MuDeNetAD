"""Predict how far each mobile item continues from its learned end."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_mobile_extra import alignments, maxima
from .shared_mobile_lengths import ends


def grid(radius, longest):
    degrees = np.arange(0, 360, 3)
    a = np.deg2rad(degrees)[:, None, None]
    step = max(1, radius // 6)
    d = np.arange(0, longest + radius // 2 + 1, step)
    y, x = np.meshgrid(np.arange(-4, 5) * step, d, indexing="ij")
    coords = np.stack(
        [np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y], -1
    )
    return coords.astype("f"), d


def sample(image, points, coords):
    m = (
        (points[:, None, None, None] + coords)
        .reshape(-1, coords.shape[2], 2)
        .astype("f")
    )
    pixels = cv.remap(image, m, None, cv.INTER_LINEAR)
    return pixels.reshape(len(points), *coords.shape[:-1])


def coverage(d, delta, length, radius):
    """Project a healthy item's interior onto each sampled direction."""
    side = (d * delta.sin()).abs()
    forward = d * delta.cos()
    return (
        (side < round(radius / 3))
        & (forward > radius - radius // 2)
        & (forward < length - radius // 2)
    )


@torch.random.fork_rng(devices=[])
def train(raw, labels, d, radius, seed, steps=400):
    torch.manual_seed(seed)
    x = torch.tensor(raw, dtype=torch.float32) / 128 - 1
    angles, length = torch.tensor(labels, dtype=torch.float32).T
    net = nn.Sequential(
        nn.Conv1d(9, 24, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(24, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    distance = torch.tensor(d)
    for j in range(steps):
        ids = torch.randint(len(x), (96,))
        # Include nearby and unrelated directions alongside aligned examples.
        offset = torch.cat(
            [
                torch.randint(-1, 2, (48,)),
                torch.randint(-7, 8, (24,)),
                torch.randint(120, (24,)),
            ]
        )
        angle = (angles[ids] / 3).round().long() + offset
        z = x[ids, angle % 120]
        delta = torch.deg2rad(angle * 3 - angles[ids])[:, None]
        target = coverage(distance, delta, length[ids, None], radius)
        if j % 2:
            z = z.flip(1)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(z).squeeze(1), target.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def extents(scores, d, sizes, r, margin):
    """Return lengths only when the two estimated profiles violate the pair."""
    short, long = sizes - r // 2
    gap = long - short
    near = (d >= 0.75 * r) & (d < short - 0.75 * gap)
    middle = (d >= short - 0.6 * gap) & (d < short - 1)
    far = (d >= short + 2) & (d < long - 1)
    if not all(x.any() for x in (near, middle, far)):
        return None
    if scores[:, near].mean(1).min() < 0.6:
        return None
    a = scores[:, middle].mean(1)
    b = scores[:, far].mean(1)
    if a.min() < 0.5 - margin:
        # Fit a step to the occupied prefix for unexpectedly short parts.
        widths = np.where(b > 0.5, sizes[1], sizes[0])
        for j in np.flatnonzero(a < 0.5 - margin):
            prefix = np.cumsum(scores[j] - 0.5)
            allowed = (d >= r) & (d <= short - gap / 3)
            if not allowed.any():
                return None
            widths[j] = d[np.argmax(np.where(allowed, prefix, -np.inf))] + r // 2
        return widths
    if b.min() > 0.5 + margin:
        return np.repeat(sizes[1], 2)
    if b.max() < 0.5 - margin and a.min() > 0.5 + margin:
        return np.repeat(sizes[0], 2)
    return None


@dataclass
class Rays:
    net: nn.Module
    coords: np.ndarray
    distance: np.ndarray
    sizes: np.ndarray
    radius: int
    examples: int

    @classmethod
    def learn(cls, model, space, images, rows, seed):
        coords, d = grid(space.radius, model.sizes[-1])
        samples = []
        labels = []
        for im, row in zip(images, rows, strict=True):
            pts = maxima(im, space)
            matched = alignments(model, im, row, pts)
            if matched is None:
                continue
            ids, angles = matched
            samples.extend(sample(im, pts[ids], coords))
            labels.extend(np.c_[angles, model.sizes])
        if len(samples) < 16:
            return None
        net = train(np.stack(samples), np.stack(labels), d, space.radius, seed)
        return cls(net, coords, d, model.sizes, space.radius, len(samples))

    def predict(self, image, points):
        x = (
            torch.tensor(sample(image, points, self.coords), dtype=torch.float32) / 128
            - 1
        )
        prob = self.net(x.flatten(0, 1)).sigmoid().reshape(len(points), 120, -1)
        interior = (self.distance >= self.radius * 0.75) & (
            self.distance < self.sizes[0] - self.radius
        )
        ids = prob[:, :, interior].mean(2).argmax(1)
        return ids.numpy() * 3, prob[torch.arange(len(points)), ids].numpy()

    def options(self, image, extra):
        candidates, score = extra.candidates(image)
        if len(score) < 2:
            return {}
        points = candidates[np.argsort(-score)[:2]]
        angles, profiles = self.predict(image, points)
        out = {}
        for name, margin in [("open", 0), ("confident", 0.2)]:
            widths = extents(profiles, self.distance, self.sizes, self.radius, margin)
            if widths is None:
                continue
            axis = np.stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))], 1)
            mid = points + (widths[:, None] / 2 - self.radius // 2) * axis
            pair = np.c_[widths, np.zeros((2, 2)), mid, angles]
            out[name] = ends(
                image.shape, pair, [False, False], self.sizes, round(0.85 * self.radius)
            )
        return out
