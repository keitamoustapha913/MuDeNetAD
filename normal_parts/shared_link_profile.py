"""Predict a hidden cross section of a thin link from its two neighbors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import median_filter
from torch import nn

from .shared_link_trace import strip
from .shared_thick_parts import measure


@dataclass
class Profile:
    context: np.ndarray
    target: np.ndarray
    center: np.ndarray
    width: int
    extra: np.ndarray


def detached(mask):
    """Find separate material only when one component spans the whole strip."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    spans = np.flatnonzero(stats[1:, cv.CC_STAT_WIDTH] == mask.shape[1]) + 1
    if len(spans) != 1:
        return np.zeros_like(mask, dtype=bool)
    return mask & (labels != spans[0])


def project(p, mask):
    row = np.rint(p.across).astype(int) + mask.shape[0] // 2
    col = np.rint(p.along).astype(int) + mask.shape[1] // 2
    valid = (row >= 0) & (col >= 0) & (row < mask.shape[0]) & (col < mask.shape[1])
    out = np.zeros_like(valid)
    out[valid] = mask[row[valid], col[valid]]
    return out


def describe(pixels, radius, robust=False):
    """Center a triplet on the average path position at its two outer slices."""
    if pixels.shape[1] <= 2 * radius:
        return None
    rgb = pixels.astype("f")
    signal = rgb - rgb.mean(2, keepdims=True)
    col = np.arange(pixels.shape[1])
    peaks = signal[np.linalg.norm(signal, axis=2).argmax(0), col]
    color = np.median(peaks, axis=0)
    if color @ color < 100:
        return None
    strength = (signal @ color / (color @ color)).clip(0, 1)
    weights = (strength - 0.35).clip(0)
    total = weights.sum(0)
    valid = total > 0
    if not valid.any():
        return None
    line = np.interp(
        col, col[valid], (np.arange(len(weights)) @ weights[:, valid]) / total[valid]
    )
    if robust:
        # Keep a distant object from shifting the local path away from the link.
        reference = median_filter(line, size=6 * radius + 1, mode="nearest")
        nearby = abs(np.arange(len(weights))[:, None] - reference) <= 2 * radius
        local = weights * nearby
        mass = local.sum(0)
        usable = mass > 0
        line[usable] = (np.arange(len(weights)) @ local[:, usable]) / mass[usable]
        line[~usable] = reference[~usable]
        strength = strength * nearby
    mid = col[radius:-radius]
    center = (line[mid - radius] + line[mid + radius]) / 2
    offsets = np.arange(-2 * radius, 2 * radius + 1)
    rows = (center[:, None] + offsets).astype("f")

    def sample(delta):
        coords = np.broadcast_to((mid + delta)[:, None], rows.shape).astype("f")
        return cv.remap(strength, coords, rows, cv.INTER_LINEAR)

    return Profile(
        np.hstack([sample(-radius), sample(radius)]),
        sample(0),
        center - len(weights) // 2,
        len(col),
        detached(weights > 0),
    )


@torch.random.fork_rng(devices=[])
def fit(train, seed, shuffle=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.vstack([r.context for r in train]))
    y = torch.from_numpy(np.vstack([r.target for r in train]))
    net = nn.Sequential(nn.Linear(x.size(1), 64), nn.SiLU(), nn.Linear(64, y.size(1)))
    if shuffle:
        y = y[torch.randperm(len(y))]
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(350):
        idx = torch.randint(len(x), (256,))
        loss = (net(x[idx]) - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(r):
        return net(torch.from_numpy(r.context)).numpy()

    return predict


def interpolate(r):
    a, b = np.hsplit(r.context, 2)
    return (a + b) / 2


def errors(r, predict):
    return np.linalg.norm(r.target - predict(r), axis=1)


def paint(p, r, scores, limit, radius):
    active = scores > limit
    if not active.any():
        return None
    out = np.zeros_like(p.along, dtype=bool)
    runs = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for a, b in runs:
        left = a + radius - r.width // 2
        right = b - 1 + radius - r.width // 2
        pad = max(1, (radius - (b - a)) / 2)
        low, high = np.percentile(r.center[a:b], [10, 90])
        out |= (
            (p.along >= left - pad)
            & (p.along <= right + pad)
            & (p.across >= low - radius / 2)
            & (p.across <= high + radius / 2)
        )
    return out


class Profiles:
    archive = "shared_link_tips_results.txt"
    baseline = "traced_tip"

    def __init__(self, images, xs, n, inventory, sections, seed):
        self.methods = {}
        self.details = []
        if not sections.step or not inventory.methods or not 0 < n < len(images):
            return
        self.cut = inventory.body.base.cut
        self.k = inventory.body.base.k
        pairs = [
            measure(im, x, self.cut, self.k) for im, x in zip(images, xs, strict=True)
        ]
        if any(isinstance(p, int) for p in pairs):
            return
        self.radius = max(2, round(np.median([p.density for p in pairs[:n]])))
        records = [self.read(im, p) for im, p in zip(images, pairs, strict=True)]
        if any(r is None for r in records):
            return
        local = [self.read(im, p, True) for im, p in zip(images, pairs, strict=True)]
        typical = np.median(np.vstack([r.target for r in local[:n]]), axis=0)
        for name, predict in [
            ("linear_profile", interpolate),
            ("shuffled_profile", fit(records[:n], seed, True)),
            ("neural_profile", fit(records[:n], seed)),
            ("local_average", interpolate),
            ("local_typical", lambda r: typical),
            ("local_neural", fit(local[:n], seed)),
        ]:
            source = local if name.startswith("local_") else records
            validation = np.concatenate([errors(r, predict) for r in source[n:]])
            limit = validation.max()
            self.methods[name] = predict, limit
            self.details.append(
                f"profile {name} {self.radius} {validation.mean():.5f} {limit:.5f}"
            )

        self.extra_limit = max(self.radius**2, max(r.extra.sum() for r in records))
        self.details.append(f"detached limit {self.extra_limit}")
        self.methods["separate_average"] = self.methods["local_average"]
        self.methods["separate_neural"] = self.methods["local_neural"]

    def read(self, im, p, robust=False):
        if not isinstance(p, int):
            pixels = strip(im, p)
            if pixels is not None:
                return describe(pixels, self.radius, robust)

    def locate(self, im, x, prior):
        outputs = dict.fromkeys(self.methods)
        if not outputs or prior.any():
            return outputs
        p = measure(im, x, self.cut, self.k)
        r = self.read(im, p)
        if r is not None:
            local = self.read(im, p, True)
            for name, (predict, limit) in self.methods.items():
                if name.startswith("separate_") and r.extra.sum() > self.extra_limit:
                    outputs[name] = project(p, r.extra)
                    continue
                sample = local if name.startswith(("local_", "separate_")) else r
                outputs[name] = paint(
                    p, sample, errors(sample, predict), limit, self.radius
                )
        return outputs
