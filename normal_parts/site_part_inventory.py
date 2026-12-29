"""Discover repeated interiors and learn a consistent two-type mixture."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .area_landmarks import interiors
from .site_patch_location import resize


def peaks(image, group):
    _, labels, ids = group.regions(image)
    mask = np.isin(labels, ids).astype("B")
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(mask, contours, -1, 1, -1)
    return interiors(mask)


def scale(points, cell):
    x, y = points[..., :2].astype(int).transpose(2, 0, 1)
    sizes = np.sort(np.where(cell[y, x], points[..., 2], 0))[:, ::-1]
    typical = np.median(sizes, axis=0)
    count = int((typical > typical[0] / 2).sum())
    if count < 2 or count == len(typical):
        return None
    radius = round(float(np.median(sizes[:, :count])))
    if radius >= 3:
        return count, radius


def observe(image, cell, count, radius):
    # Outward gradients along a ring vote for its center.
    side = int(1.5 * radius)
    y, x = np.mgrid[-side : side + 1, -side : side + 1]
    kernel = np.exp(-(((np.hypot(x, y) / radius - 1) / 0.17) ** 2))
    small = cv.resize(image, cell.shape[::-1], interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype("f")
    a, b = [cv.Sobel(gray, cv.CV_32F, i, 1 - i) for i in [1, 0]]
    mag = np.hypot(a, b) + 40
    score = sum(
        cv.filter2D(v / mag, cv.CV_32F, (k / radius * kernel).astype("f"))
        for v, k in [(a, x), (b, y)]
    )
    score[~cell] = -np.inf
    b, g, r = cv.split(small.astype("f"))
    features = np.dstack(
        [small, (g - b) / (r - b).clip(15), g / r.clip(20), b / r.clip(20)]
    )
    y, x = np.indices(cell.shape)
    mask = np.zeros(cell.shape, "B")
    rows = []
    for _ in range(count):
        _, value, _, (u, v) = cv.minMaxLoc(score)
        if not np.isfinite(value):
            return None
        inside = (x - u) ** 2 + (y - v) ** 2 < (0.77 * radius) ** 2
        rows.append(np.percentile(features[inside], [10, 50, 90], axis=0).ravel())
        cv.circle(mask, (u, v), radius, 1, -1)
        cv.circle(score, (u, v), round(1.45 * radius), -np.inf, -1)
    return np.stack(rows), mask


@torch.random.fork_rng(devices=[])
def counts(train, rows, seed):
    torch.manual_seed(seed)
    mean = train.mean((0, 1))
    std = train.std((0, 1)).clip(0.001)
    x = torch.tensor((train - mean) / std, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 16), nn.Tanh(), nn.Linear(16, 1), nn.Sigmoid()
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(250):
        p = net(x).squeeze(-1)
        # Encourage stable counts, decisive assignments and use of both types.
        loss = p.sum(1).var() + (p * (1 - p)).mean() + 2 * (p.mean() - 0.5) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (
            net(torch.tensor((rows - mean) / std, dtype=torch.float32))
            .squeeze(-1)
            .numpy()
            .sum(1)
        )


def review(images, group, regions, alerts, seed, *, memory=None):
    train, val, _ = images
    shape = group.regions(train[0])[1].shape
    result = {}
    points = np.stack([peaks(im, group) for im in train])
    for j, cell in enumerate(resize(regions, shape)):
        params = scale(points, cell)
        if params is None:
            continue
        samples = [observe(im, cell, *params) for batch in images for im in batch]
        n = len(train)
        stop = n + len(val)
        if any(s is None for s in samples[:stop]):
            continue
        data = np.stack([s[0] if s is not None else samples[0][0] for s in samples])
        scores = counts(data[:n], data, seed)
        expected = round(float(np.median(scores[:n])))
        if (
            not 0 < expected < params[0]
            or np.mean(np.rint(scores[n:stop]) == expected) < 0.85
        ):
            continue
        normal = scores[:stop]
        mismatch = (scores[stop:] < normal.min()) | (scores[stop:] > normal.max())
        # Preserve evidence already localized to a different region.
        isolated = ~np.delete(alerts, j, axis=1).any(1)
        envelope = np.mean([s[1] for s in samples[:n]], axis=0) > 0.05
        for i in np.flatnonzero(mismatch & isolated):
            result[i] = result.get(i, False) | envelope
        if memory is not None:
            from . import site_interior_memory

            key = (cell.tobytes(), params)
            if key not in memory:
                memory[key] = site_interior_memory.review(images, cell, *params)
            for i, mask in memory[key].items():
                if isolated[i]:
                    result[i] = mask
    return result
