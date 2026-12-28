"""Discover regions alternating between two appearances in healthy photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_surface_contrast import Surface, local_outline, patches, scores


def downsample(images):
    return np.stack(
        [
            cv.resize(im, None, fx=0.125, fy=0.125, interpolation=cv.INTER_AREA)
            for im in images
        ]
    ).astype("f")


def fit(t, seed, steps=800):
    """Learn two ordered normal intensity modes and their weights at each location."""
    nn = torch.nn
    a = torch.from_numpy(t.min(3).reshape(len(t), -1) / 255)
    loc = a.mean(0)
    sd = a.std(0).clip(min=0.015)
    a = (a - loc) / sd
    h, w = t.shape[1:3]
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
    )
    xy = torch.stack([x, y], 2).reshape(-1, 2)
    inp = torch.cat(
        [
            xy,
            *[
                fn(xy * scale * np.pi)
                for scale in (1, 2, 4, 8)
                for fn in (torch.sin, torch.cos)
            ],
        ],
        1,
    )

    def decode(z):
        center = z[:, :1]
        gap = nn.functional.softplus(z[:, 1:2] + 1)
        means = torch.cat([center - gap / 2, center + gap / 2], 1)
        logsd = z[:, 2:4].clamp(-3, 1)
        return means, logsd, z[:, 4:].log_softmax(1)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(inp.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 6),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            j = torch.randint(len(inp), (512,))
            obs = a[torch.randint(len(a), (512,)), j, None]
            mu, logsd, logw = decode(net(inp[j]))
            prob = logw - logsd - 0.5 * ((obs - mu) * torch.exp(-logsd)).square()
            loss = -prob.logsumexp(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu, logsd, logw = decode(net(inp))
            return (
                torch.cat(
                    [
                        mu * sd[:, None] + loc[:, None],
                        logsd.exp() * sd[:, None],
                        logw.exp(),
                    ],
                    1,
                )
                .reshape(h, w, 6)
                .numpy()
            )


@dataclass
class Support:
    region: np.ndarray
    scale: int
    cut: float


def discover(m, train):
    """Join separated parts of the variable surface when the largest area qualifies."""
    low, high, sd_low, sd_high, u, v = m.transpose(2, 0, 1)
    sep = (high - low) / (sd_low + sd_high)
    between = (high - low) * np.sqrt(u * v)
    if between.max() <= 0:
        return None
    _, active = cv.threshold(
        np.uint8(between / between.max() * 255), 0, 1, cv.THRESH_OTSU
    )
    count, labels, stats, _ = cv.connectedComponentsWithStats(active)
    if count < 2:
        return None
    largest = stats[1:, 4].argmax() + 1
    separated = np.bincount(labels[sep > 2], minlength=count)
    eligible = 2 * separated >= stats[:, 4]
    eligible[0] = False
    if not eligible[largest]:
        return None
    # A thin gap can split one surface into multiple connected regions.
    points = cv.findNonZero(eligible[labels].astype("B"))
    hull = np.zeros_like(active)
    cv.fillConvexPoly(hull, cv.convexHull(points), 1)
    radius = cv.distanceTransform(hull, cv.DIST_L2, 5).max()
    if not np.isfinite(radius) or radius > max(hull.shape):
        return None
    scale = int(np.rint(radius / 2)) * 8
    if scale < 16:
        return None
    region = cv.resize(hull.astype("f"), train.shape[1:3][::-1]) > 0.5
    values = np.concatenate([im[region][::8].min(1) for im in train])
    cut = cv.threshold(values, 0, 255, cv.THRESH_OTSU)[0]
    return Support(region, scale, cut)


def supported(rows, strong):
    """Require an adjacent center above the same limit, regardless of patch width."""
    points = {tuple(p) for p in rows[strong, :2].astype(int)}
    neighbors = {
        (y + dy, x + dx)
        for y, x in points
        for dy in (-4, 0, 4)
        for dx in (-4, 0, 4)
        if dx or dy
    }
    return np.array(
        [
            flag and tuple(p) in neighbors
            for flag, p in zip(strong, rows[:, :2].astype(int), strict=True)
        ],
        dtype=bool,
    )


NAMES = ("exposure_peak", "exposure_adjacent")


def learn(train, val, seed):
    support = discover(fit(downsample(train), seed), train)
    return Surface.learn(support, train, val)


def options(model, im, prior):
    if model is None or prior.any():
        return [prior] * len(NAMES)
    rows = patches(im, model.region, model.cut, model.scale)
    if not len(rows):
        return [prior] * len(NAMES)
    response = scores(rows, model.models, model.scale)
    interior, local = (response > model.limits).T
    results = []
    for keep, spot in [
        (interior, local),
        (supported(rows, interior), supported(rows, local)),
    ]:
        mask = model.occupied & (im.min(2) > model.cut) if keep.any() else prior
        if spot.any():
            peak = np.where(spot, response[:, 1], -np.inf).argmax()
            mask = mask | local_outline(im, rows[peak, :2].astype(int), model.scale)
        results.append(mask)
    return results
