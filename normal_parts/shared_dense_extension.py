"""Learn to detect cuts and bends beyond a recurring foreground component."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_dense_objects import objects


def poses(mask):
    centers, _, labels, keep = objects(mask)
    for c, i in zip(centers, keep, strict=True):
        y, x = np.where(labels == i)
        xy = np.stack([x, y], 1) - c
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        u = xy @ axis
        v = xy @ np.array([-axis[1], axis[0]])
        # Place the broader end to the right, independent of camera angle.
        if (u * v * v).sum() < 0:
            axis = -axis
        mat = cv.getRotationMatrix2D(
            tuple(c * 2 + 0.5), np.degrees(np.arctan2(axis[1], axis[0])), 1
        )
        mat[:, 2] += np.array([24, 24]) - c * 2 - 0.5
        yield mat


def span(x):
    """Estimate the interval between a bright body and the end of its fainter continuation."""
    median = np.median(x, axis=0)
    line = median[24]
    bright = np.flatnonzero(line > 0.6 * line.max())
    faint = np.flatnonzero(line > 1.5 * np.median(median))
    if not len(bright) or not len(faint) or faint[-1] - bright[-1] < 12:
        raise ValueError("No consistent extension")
    return int(bright[-1] + 1), int(faint[-1] + 1)


def pixels(x):
    return torch.tensor(x).float()[:, None].sub(30).div(40).clamp(0, 1)


def grid(bounds):
    return torch.meshgrid(torch.arange(-7, 8), torch.arange(*bounds), indexing="ij")


def sample(x, u, v):
    coords = torch.stack([u / 43.5 - 1, v / 24], -1)
    return nn.functional.grid_sample(
        x, coords.expand(len(x), -1, -1, -1), align_corners=True, padding_mode="border"
    )


@torch.random.fork_rng(devices=[])
def fit(x, bounds, seed, steps=900):
    torch.manual_seed(seed)
    start, stop = bounds
    width = stop - start
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(15 * width, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    yy, xx = grid(bounds)
    x = pixels(x)
    labels = torch.arange(96) % 3
    bend = (labels == 1)[:, None, None]
    short = (labels == 2)[:, None, None]

    def r():
        return torch.rand((96, 1, 1))

    for _ in range(steps):
        batch = x[torch.randint(len(x), (96,))]
        d = (xx - (start - 1) - r() * int(0.6 * width)).clamp(min=0)
        v = (
            yy
            + (r() - 0.5) * 0.11 * (xx - start)
            - bend * (2 * (r() > 0.5).float() - 1) * (0.35 + r() * 0.9) * d
        )
        v = v + short * (xx > start + r() * int(2 * width / 3)) * 12
        a = sample(batch, xx + 0 * v, v)
        loss = nn.functional.cross_entropy(net(a), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, x, bounds):
    yy, u = grid(bounds)
    batch = pixels(x)
    logits = []
    for t in (0, -0.045, 0.045):
        v = yy + t * (u - bounds[0])
        logits.append(net(sample(batch, u, v)).numpy())
    s = np.stack(logits)
    margin = s[:, :, 1:].max(2) - s[:, :, 0]
    return margin[0], margin.min(0), s[0, :, 1:].argmax(1) == 0


def outline(x, bounds, bent, trace=True):
    start, stop = bounds
    y, u = np.indices(x.shape)
    v = abs(y - 24)
    region = (u >= start) & (u < stop)
    base = region & (v <= 2)
    if not trace:
        return base
    if not bent:
        # Locate the first sustained gap in the expected center line.
        gap = x[22:27, start:stop].max(0) < 48
        cuts = np.flatnonzero(gap[1:] & gap[:-1])
        return base & (u >= start + (cuts[0] if len(cuts) else 0))
    fg = (x >= 48) & region
    _, labels = cv.connectedComponents(fg.astype("B"))
    ids = np.unique(labels[base & fg])
    observed = np.isin(labels, ids)
    if observed.sum() > 2 * base.sum():
        return base
    return base | (cv.dilate(observed.astype("B"), np.ones((3, 3), "B")) > 0)


def project(mask, mat, shape):
    return (
        cv.warpAffine(
            mask.astype("B"),
            mat,
            shape[::-1],
            flags=cv.WARP_INVERSE_MAP | cv.INTER_NEAREST,
        )
        > 0
    )
