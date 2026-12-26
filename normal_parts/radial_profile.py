"""Measure radial evidence for a complete part around a possible opening."""

import cv2 as cv
import numpy as np


def axes():
    angles = np.arange(128) * 2 * np.pi / 128
    return np.stack([np.cos(angles), np.sin(angles)], 1)


def profile(gray, center, radius):
    coords = np.float32(
        center + axes()[:, None, :] * np.linspace(0.1, 5, 160)[None, :, None] * radius
    )
    gray = cv.GaussianBlur(gray.astype("f"), (0, 0), max(0.6, radius * 0.06))
    level = cv.remap(gray, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
    slope = np.gradient(level, axis=1)
    return level, slope, coords


def measure(gray, center, radius):
    field, slope, _ = profile(gray, center, radius)
    core = field[:, :20]
    inside = np.argmax(slope[:, 16:42].mean(0)) + 16
    outside = np.argmax(-slope[:, inside + 8 :].mean(0)) + inside + 8
    band = field[:, inside:outside]
    high = band.mean(1)
    low = core.mean(1)
    after = field[:, outside : outside + 10].mean(1)
    contrast = high.mean() - low.mean()
    strength = max(contrast, 1)
    return np.array(
        [
            inside,
            outside,
            contrast,
            core.std() / strength,
            (high > low).mean(),
            (high > after).mean(),
            slope[:, inside].mean() / strength,
            -slope[:, outside].mean() / strength,
            (slope[:, inside] > 0).mean(),
            (slope[:, outside] < 0).mean(),
        ]
    )


def centers(image, warning):
    from .opening_scan import openings

    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    y, x = np.nonzero(warning)
    r = np.sqrt(len(y) / np.pi)
    for c, area, _, _ in openings(image, np.percentile(gray, 40) + 10):
        if np.linalg.norm(c - [x.mean(), y.mean()]) < 0.6 * r:
            yield c, np.sqrt(area / np.pi), measure(gray, c, np.sqrt(area / np.pi))


def trace(signal, anchor, scale):
    energy = np.log1p(np.maximum(signal, 0) / (np.median(abs(signal)) + 1))
    energy -= ((np.arange(signal.shape[1]) - anchor) / scale) ** 2
    best = energy[0]
    back = []
    for row in np.vstack((energy[1:], energy)):
        table = (
            np.lib.stride_tricks.sliding_window_view(
                np.pad(best, 5, constant_values=-np.inf), 11
            )
            - 0.08 * np.arange(-5, 6) ** 2
        )
        back.append(table.argmax(1) - 5)
        best = row + table.max(1)
    j = best.argmax()
    ids = [j]
    for step in reversed(back):
        j += step[j]
        ids.append(j)
    return np.roll(ids[::-1][64:192], 64)


def outlines(image, prior):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for center, r, v in centers(image, prior):
        _, slope, coords = profile(gray, center, r)

        def polygon(ids, coords=coords):
            poly = np.rint(coords[np.arange(128), ids]).astype(np.int32)
            return cv.fillPoly(np.zeros_like(gray), [poly], 1) > 0

        inner = polygon(trace(slope, v[0], 8))
        for scale in (10, 20, 40):
            outer = polygon(trace(-slope, v[1], scale))
            yield v, scale, inner, outer


def learn(train, seed):
    import torch
    from torch import nn

    from .opening_scan import discover

    samples = discover(train)
    if not samples:
        return None
    rng = np.random.default_rng(seed)
    rows = []
    for i, c, area, _, _ in samples:
        gray = cv.cvtColor(train[i], cv.COLOR_BGR2GRAY)
        radius = np.sqrt(area / np.pi)
        direction = axes()[rng.integers(128)]
        for label, offset in ((1, 0), (0, rng.uniform(0.5, 2))):
            rows.append((measure(gray, c + direction * offset * radius, radius), label))
    x, y = (
        torch.tensor(np.asarray(a), dtype=torch.float32)
        for a in zip(*rows, strict=True)
    )
    x = x.clamp(-200, 200)
    mean = x.mean(0)
    std = x.std(0).clamp(min=1e-4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(500):
            idx = torch.randint(len(x), (128,))
            logits = net((x[idx] - mean) / std)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean, std


def confidence(model, v):
    import torch

    net, mean, std = model
    with torch.no_grad():
        return (
            net((torch.tensor(v, dtype=torch.float32).clamp(-200, 200) - mean) / std)
            .sigmoid()
            .item()
        )


def correct(model, image, prior):
    from .outline_pool import crop

    if model is None or crop(prior) is None:
        return prior
    best = 0.0
    result = prior
    for v, scale, inner, outer in outlines(image, prior):
        if scale != 40:
            continue
        band = outer & ~inner
        agreement = (prior & band).sum() / (prior | band).sum()
        if agreement >= 0.6 and agreement > best and confidence(model, v) > 0.5:
            best = agreement
            result = (prior & outer) | band
    return result


class RadialInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .edge_teacher import EdgeInspector

        prior = EdgeInspector.learn(train, val, seed)
        usable = prior.route == "mobile" and prior.inventory is not None
        return cls(prior, learn(train, seed) if usable else None)

    def predict(self, image):
        prior = self.prior.predict(image)
        if (
            self.model is None
            or not prior.any()
            or self.prior.inventory.predict(image).any()
        ):
            return prior
        return correct(self.model, image, prior)
