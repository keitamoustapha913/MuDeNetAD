"""Learn to trim broad warnings using the surrounding material as a reference."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def examples(images, area, seed, n, reflective):
    rng = np.random.default_rng(seed)
    points = np.argwhere(area)
    for i in range(n):
        im = images[i % len(images)]
        y, x = points[rng.integers(len(points))]
        y, x = np.clip((y - 56, x - 56), 0, np.array(area.shape) - 112)
        patch = im[y : y + 112, x : x + 112]
        a = rng.uniform(0, np.pi)
        d = rng.uniform(10, 44) * np.array([np.cos(a), np.sin(a)])
        target = np.zeros((112, 112), "B")
        cv.line(
            target,
            tuple(np.rint(56 - d).astype(int)),
            tuple(np.rint(56 + d).astype(int)),
            1,
            int(rng.integers(3, 14)),
        )
        size = int(rng.integers(2, 10)) * 2 + 1
        m = (
            cv.dilate(target, cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size)))
            > 0
        )
        alpha = cv.GaussianBlur(target.astype("f"), (7, 7), rng.uniform(0.6, 1.7))[
            ..., None
        ]
        if reflective:
            b = np.array([-np.sin(a), np.cos(a)])
            yx = np.indices((112, 112), dtype="f") - 56
            cross = b[0] * yx[1] + b[1] * yx[0]
            bright = rng.uniform(65, 205) * np.exp(
                -0.5 * ((cross + rng.uniform(-2, 2)) / rng.uniform(0.5, 2.5)) ** 2
            )
            color = rng.uniform(20, 85, (1, 1, 3)) + bright[:, :, None]
        else:
            color = rng.uniform(20, 215, (1, 1, 3))
        texture = cv.resize(rng.uniform(-50, 50, (10, 10)).astype("f"), (112, 112))[
            ..., None
        ]
        edited = (
            np.rint(patch * (1 - alpha) + alpha * (color + texture))
            .clip(0, 255)
            .astype("B")
        )
        yield patch, edited, target > 0, m


def surround(im, m):
    ring = (cv.dilate(m.astype("B"), np.ones((9, 9), "B")) > 0) & ~m
    return ring


def ratio(im, m):
    ring = surround(im, m)
    if not ring.any():
        return 0.0
    return np.linalg.norm(im[m].std(0)) / (np.linalg.norm(im[ring].std(0)) + 1)


def edge_score(im, m):
    ring = surround(im, m)
    bg = im[ring].astype("f")
    edge = m & ~cv.erode(m.astype("B"), np.ones((3, 3), "B")).astype(bool)
    return np.median(np.linalg.norm(im[edge] - bg.mean(0), axis=1)) / (
        np.linalg.norm(bg.std(0)) + 1
    )


def features(im, m):
    ring = surround(im, m)
    bg = im[ring].astype("f")
    z = im.astype("f")
    center = bg.mean(0)
    sd = np.linalg.norm(bg.std(0)) + 1
    diff = np.linalg.norm(z - center, axis=2)
    scale = np.linalg.norm(z[m].std(0)) + 1
    out = [
        diff / sd,
        diff / scale,
        np.linalg.norm(z - cv.blur(z, (5, 5)), axis=2) / scale,
    ]
    for k in [3, 7]:
        out.extend(
            [
                cv.blur(diff, (k, k)) / scale,
                cv.dilate(diff, np.ones((k, k), "B")) / scale,
            ]
        )
    return np.log1p(np.stack(out, 2)[m])


@torch.random.fork_rng(devices=[])
def learn(pairs, limit, seed):
    torch.manual_seed(seed)
    rows = [
        (features(ed, m), target[m])
        for _, ed, target, m in pairs
        if ratio(ed, m) > limit
    ]
    if not rows:
        return None
    x = torch.from_numpy(np.concatenate([f for f, _ in rows]))
    y = torch.from_numpy(np.concatenate([t for _, t in rows])).float()
    net = nn.Sequential(
        nn.Linear(x.shape[1], 24),
        nn.SiLU(),
        nn.Linear(24, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(500):
        idx = torch.randint(len(x), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def decode(net, im, m):
    z = np.zeros_like(m)
    z[m] = net(torch.from_numpy(features(im, m)))[:, 0].numpy() > 0
    return z


def cutoff(expanded, exact):
    """Pick a boundary contrast threshold with minimum balanced error."""
    if not expanded or not exact:
        return None
    scores = np.unique(expanded + exact)
    if len(scores) < 2:
        return None
    splits = (scores[1:] + scores[:-1]) / 2
    errors = (np.asarray(expanded)[:, None] > splits).mean(0) + (
        np.asarray(exact)[:, None] <= splits
    ).mean(0)
    if errors.min() >= 1:
        return None
    return float(splits[errors.argmin()])


@dataclass
class Border:
    net: nn.Module
    limit: float
    boundary: float

    @classmethod
    def fit(cls, train, area, seed):
        if min(area.shape) < 112 or not area.any() or not len(train):
            return None
        pairs = [
            p for shiny in [True, False] for p in examples(train, area, 42, 1024, shiny)
        ]
        limit = max(ratio(im, m) for im, _, _, m in pairs)
        expanded = [edge_score(ed, m) for _, ed, _, m in pairs if ratio(ed, m) > limit]
        exact = [edge_score(ed, g) for _, ed, g, _ in pairs if ratio(ed, g) > limit]
        boundary = cutoff(expanded, exact)
        if boundary is None:
            return None
        net = learn(pairs, limit, seed)
        return cls(net, float(limit), boundary) if net is not None else None

    def refine(self, im, m):
        if (
            not m.any()
            or ratio(im, m) <= self.limit
            or edge_score(im, m) > self.boundary
        ):
            return m
        result = decode(self.net, im, m)
        return result if result.any() else m
