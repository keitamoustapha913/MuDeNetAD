"""Distill automatically discovered centers into one shared response map."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(im, r):
    scale = 4 / r
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv.INTER_AREA,
    )


def crops(images, points, r, seed, n=2000):
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.arange(40), np.arange(40))
    images = [gray(im, r) for im in images]
    points = (points + 0.5) * 4 / r - 0.5
    crop = []
    target = []
    for i in rng.integers(len(images), size=n):
        c = points[i]
        center = (
            c[rng.integers(len(c))]
            if rng.random() < 0.65
            else rng.uniform([0, 0], images[i].shape[1::-1])
        )
        scale = rng.uniform(0.9, 1.1)
        mat = cv.getRotationMatrix2D(tuple(center), rng.uniform(-20, 20), scale)
        mat[:, 2] += rng.uniform(8, 32, 2) - center
        im = images[i]
        crop.append(cv.warpAffine(im, mat, (40, 40)))
        x, y = (c @ mat[:, :2].T + mat[:, 2]).T
        target.append(
            np.exp(-((u[:, :, None] - x) ** 2 + (v[:, :, None] - y) ** 2).min(2) / 5)
        )
    return np.stack(crop), np.stack(target)


def fit(sets, seed, steps=650):
    x, y = [
        torch.from_numpy(np.concatenate(z)).float()[:, None]
        for z in zip(*sets, strict=True)
    ]
    x = x / 128 - 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            idx = torch.randint(len(x), (24,))
            z = net(x[idx]).sigmoid()
            loss = ((z - y[idx]).square() * (1 + 12 * y[idx])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def responses(net, images, r):
    x = (
        torch.from_numpy(np.stack([gray(im, r) for im in images])).float()[:, None]
        / 128
        - 1
    )
    maps = torch.cat([net(z).sigmoid() for z in x.split(12)])[:, 0].numpy()

    return maps


def centers(m, peaks, r):
    """Integrate each local response in the original image coordinate system."""
    row = []
    for a, b in peaks:
        u, v = (np.array([a, b]) + 0.5) * 4 / r - 0.5
        x, y = round(u), round(v)
        top, left = max(0, y - 5), max(0, x - 5)
        mass = m[top : y + 6, left : x + 6] ** 2
        dy, dx = np.indices(mass.shape)
        mass *= (dx + left - u) ** 2 + (dy + top - v) ** 2 <= 25
        total = mass.sum()
        if total < 1e-8:
            row.append([a, b])
            continue
        cx = left + (dx * mass).sum() / total
        cy = top + (dy * mass).sum() / total
        row.append([(cx + 0.5) * r / 4 - 0.5, (cy + 0.5) * r / 4 - 0.5])
    return np.asarray(row).reshape(-1, 2)


def search(m, r, k):
    """Control without gradient proposals at inference."""
    field = m.copy()
    points = []
    for _ in range(k):
        _, value, _, (x, y) = cv.minMaxLoc(field)
        if value < 0:
            raise ValueError("Too many centers for this search area")
        points.append(((x + 0.5) * r / 4 - 0.5, (y + 0.5) * r / 4 - 0.5))
        cv.circle(field, (x, y), 11, -1, -1)
    return centers(m, points, r)


def locate(net, images, pop):
    """Return one learned position per candidate, retaining candidate rank."""
    from .site_route import peaks_at

    peaks = peaks_at(images, pop.radius, pop.count)
    maps = responses(net, images, pop.radius)
    return np.stack(
        [centers(m, row[:, 1:], pop.radius) for m, row in zip(maps, peaks, strict=True)]
    )
