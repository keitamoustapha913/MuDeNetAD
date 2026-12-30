"""Refine an ambiguous axis by jointly predicting direction and endpoint."""

import numpy as np
import torch
from torch import nn

from . import (
    extent_dense,
    site_profile_completion,
    site_profile_direction,
    site_profile_inventory,
)


def patches(image, centers, angles, scale):
    offsets = np.arange(-12, 13, 3)
    return extent_dense.sample(
        image, centers, scale, angles[:, None] + offsets, compact=False
    )


def encode(strips):
    x = torch.tensor(strips).float() / 128 - 1
    return nn.functional.avg_pool2d(x.reshape(-1, 1, 49, 106), (3, 1), (3, 1))[:, 0]


@torch.random.fork_rng(devices=[])
def fit(selected, pairs, scale, expected, seed, steps=250, *, distant_negatives=False):
    torch.manual_seed(seed)
    start, end = pairs.transpose(2, 0, 1, 3)
    direction = end - start
    lengths = np.linalg.norm(direction, axis=2, keepdims=True)
    if np.any(lengths <= 0) or not len(selected):
        return None
    unit = direction / lengths
    centers = start + unit * scale * 0.65
    angles = np.rad2deg(np.arctan2(unit[:, :, 1], unit[:, :, 0]))
    rng = np.random.default_rng(seed)

    def training_views(im, p, a):
        if not distant_negatives:
            return patches(im, p, a, scale)[0]
        # Keep the five central views. Sample four distractors outside ±12°.
        offsets = rng.choice(np.arange(15, 348, 3), size=(len(a), 9))
        offsets[:, 2:7] = np.arange(-6, 7, 3)
        return extent_dense.sample(im, p, scale, a[:, None] + offsets, compact=False)[0]

    strips = np.concatenate(
        [
            training_views(im, p, a)
            for im, p, a in zip(selected, centers, angles, strict=True)
        ]
    )
    x = encode(strips).reshape(len(strips), 9, 16, 106)
    net = nn.Sequential(
        nn.Conv1d(16, 24, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(24, 16, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(16, 1, 5, padding=2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    # The central rotation is the contour direction. Allow small alignment errors.
    ends = torch.tensor(expected).repeat(len(selected))
    a = (torch.arange(9) - 4) / 0.8
    b = (torch.arange(106) - ends[:, None]) / 1.5
    target = (-0.5 * (a[None, :, None] ** 2 + b[:, None, :] ** 2)).flatten(1).softmax(1)
    for _ in range(steps):
        ids = torch.randint(len(x), (12,))
        data = x[ids]
        if torch.rand(()) > 0.5:
            data = data.flip(2)
        data = torch.roll(data, int(torch.randint(-1, 2, ())), 2)
        logits = net(data.flatten(0, 1)).reshape(len(ids), -1)
        loss = nn.functional.cross_entropy(logits, target[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def measure(image, record, scale, direction, net):
    pts = record[2][:2, 24, 5]
    logits = direction(site_profile_direction.views(image, pts, scale)).squeeze(-1)
    angles = logits.argmax(1).numpy() * 3
    return search(image, pts, angles, scale, net)


@torch.no_grad()
def search(image, pts, angles, scale, net):
    strips, grid = patches(image, pts, angles, scale)
    scores = net(encode(strips)).reshape(2, 9, -1).numpy()
    which, ends = np.unravel_index(scores.reshape(2, -1).argmax(1), scores.shape[1:])
    return ends, grid[np.arange(2), which]


def review(
    image, record, detector, direction, net, expected, *, measure_fn=None, limit=None
):
    scale = detector[3]
    _, lengths, grid = record
    # Column five is the detected anchor in the shared strip sampler.
    unusual = (
        lengths[:2] <= 5
        if limit is None
        else abs(expected - lengths[:2, None]).min(1) > limit
    )
    bad = unusual | site_profile_direction.conflict(record, scale)
    if bad.sum() != 1:
        return None
    k = int(bad.argmax())
    diff = abs(expected - lengths[1 - k])
    tolerance = np.ptp(expected) / 6
    if diff.min() > tolerance:
        return None
    ends, axes = (measure_fn or measure)(image, record, scale, direction, net)
    if abs(ends - expected[diff.argmin()]).max() > tolerance:
        return None
    revised = grid.copy()
    revised[k] = axes[k]
    updated = lengths.copy()
    updated[k] = ends[k]
    candidate = (None, updated, revised)
    if (
        site_profile_direction.conflict(candidate, scale).any()
        or site_profile_inventory.distances(candidate)[0, 1] < scale * 1.5
    ):
        return None
    # Either copy could be the substituted one. Preserve the reliable axis.
    cols = np.arange(grid.shape[2])
    changed = (cols >= expected.min()) & (cols < expected.max())
    return site_profile_completion.project(
        revised[:2], np.stack([changed, changed]), detector[4], image.shape[:2]
    )
