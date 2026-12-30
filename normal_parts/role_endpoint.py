"""Translate a vacancy along a connection learned from healthy foreground colors."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

METHODS = ("endpoint", "inset_endpoint")


@torch.random.fork_rng(devices=[])
def pixel(images, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, h, w, _ = images.shape
    j, i = np.mgrid[:h, :w]
    edge = np.minimum(np.minimum(i, w - 1 - i) / w, np.minimum(j, h - 1 - j) / h) < 0.08

    def sample(mask):
        y, x = np.where(mask)
        ix = rng.integers(len(y), size=(n, 512))
        return images[np.arange(n)[:, None], y[ix], x[ix]]

    data = (
        torch.tensor(np.stack([sample(edge), sample(~edge)]), dtype=torch.float32) / 255
    )
    mean = data[0].mean((0, 1))
    d, q = torch.linalg.eigh(torch.cov(data[0].flatten(0, 1).T))
    transform = q / d.clamp_min(0.00001).sqrt()
    data = (data - mean) @ transform
    net = nn.Sequential(
        nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        z = net(
            data[
                torch.arange(2)[:, None],
                torch.randint(n, (2, 512)),
                torch.randint(512, (2, 512)),
            ]
        )
        loss = (
            nn.functional.softplus(z[0]).mean() + nn.functional.softplus(-z[1]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(im):
        return (
            net((torch.tensor(im, dtype=torch.float32) / 255 - mean) @ transform)
            .squeeze(-1)
            .numpy()
        )

    return score


def direction(center, visible):
    delta = center - visible.mean(0)
    return delta / max(1e-8, np.linalg.norm(delta))


def extent(score, axis):
    mask = cv.morphologyEx(np.uint8(score > 1), cv.MORPH_OPEN, np.ones((3, 3), "B"))
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    index = 1 + np.argmax(stats[1:, 2:4] @ abs(axis))
    projected = np.argwhere(labels == index)[:, ::-1] @ axis
    return np.percentile(projected, [0.1, 99.9])


def spans(bounds, start, end):
    if bounds is None or end <= start:
        return False
    low, high = bounds
    return low <= start + (end - start) * 0.25 and high >= end - (end - start) * 0.25


def learn(images, validation, positions, models, seed):
    if not any(model[2] > 0.5 for model in models):
        return None
    score = pixel(images, seed)
    # Check that a continuous region bridges the landmark layout on healthy images.
    checks = []
    for im, points in zip(validation, positions, strict=True):
        field = score(im)
        for r, center in enumerate(points):
            visible = np.delete(points, r, axis=0)
            axis = direction(center, visible)
            checks.append(
                spans(extent(field, axis), visible.mean(0) @ axis, center @ axis)
            )
    return score if np.mean(checks) > 0.9 else None


def move(mask, offset):
    x, y = np.rint(offset)
    if x == 0 and y == 0:
        return mask
    matrix = np.float32([[1, 0, x], [0, 1, y]])
    return (
        cv.warpAffine(
            mask.astype("B"), matrix, mask.shape[::-1], flags=cv.INTER_NEAREST
        )
        > 0
    )


def offsets(score, im, center, visible, mask):
    if score is None or not mask.any():
        return np.zeros((2, 2))
    axis = direction(center, visible)
    bounds = extent(score(im), axis)
    if not spans(bounds, visible.mean(0) @ axis, center @ axis):
        return np.zeros((2, 2))
    radius = np.sqrt(mask.sum() / np.pi)
    shift = bounds[1] - center @ axis
    return np.stack([axis * shift, axis * (shift - radius / 4)])


def proposals(score, im, center, visible, mask):
    return tuple(move(mask, d) for d in offsets(score, im, center, visible, mask))
