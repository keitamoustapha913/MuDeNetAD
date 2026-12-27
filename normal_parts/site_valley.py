"""Identify distinct dark regions by learning the brightness between minima."""

from functools import partial

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_pit import Pits, SpotReview, candidates

T = np.linspace(0, 1, 17, dtype="f")


def trace(gray, a, b):
    coords = np.linspace(a, b, len(T), dtype="f")
    return cv.remap(gray, coords[None], None, cv.INTER_LINEAR).ravel()


def examples(cubes, seed, repeats=4):
    rng = np.random.default_rng(seed)
    lines = []
    lengths = []
    for im in cubes.reshape(-1, 96, 96, 3):
        g = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f"), (9, 9), 1.6)
        for _ in range(repeats):
            a, b = rng.uniform(14, 81, (2, 2))
            lines.append(trace(g, a, b))
            lengths.append(np.linalg.norm(a - b))
    g = np.array(lines)
    n = len(g)
    widths = rng.uniform(0.10, 0.47, (n, 2))
    depth = rng.uniform(0.15, 0.9, (n, 2))
    depth[: n // 2, 1] = depth[: n // 2, 0]
    dips = np.stack(
        [
            np.clip((1 - abs(T - i) / widths[:, i, None]) * 2, 0, 1) * depth[:, i, None]
            for i in [0, 1]
        ]
    )
    two = dips.max(0)

    bridge = rng.uniform(0.7, 1.0, (n, 1)) * (
        depth[:, 0, None] * (1 - T) + depth[:, 1, None] * T
    )
    one = np.maximum(two, bridge)
    # Both classes share the same backgrounds and candidate spacing.
    x = np.concatenate([g * (1 - one), g * (1 - two)])
    x += rng.normal(0, 2, x.shape)
    return np.float32(x), np.tile(lengths, 2), np.arange(2 * n) >= n


def normalize(x):
    return (x - (x[:, :1] * (1 - T) + x[:, -1:] * T)) / np.maximum(
        x.mean(1, keepdims=True), 5
    )


def inputs(x):
    return np.sort(normalize(x), axis=1).copy()


def fit(x, y, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(len(T), 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        a = torch.from_numpy(inputs(x))
        b = torch.from_numpy(y.astype("f"))
        for _ in range(400):
            k = torch.randint(len(x), (128,))
            pred = net(a[k])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(pred, b[k])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def logits(net, x):
    a = torch.from_numpy(inputs(x))
    return net(a).numpy()[:, 0]


def ridge(x):
    return normalize(x).max(1)


def group(crop, net):
    """Match the strongest minimum with the strongest distinct partner."""
    g = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f"), (9, 9), 1.6)
    d = (cv.blur(g, (25, 25)) - g) / (g + 1)
    pts = sorted(candidates(crop, 42), key=lambda p: -d[p[1], p[0]])
    if len(pts) < 2:
        return []
    profiles = np.stack([trace(g, pts[0], p) for p in pts[1:]])
    matches = np.flatnonzero(logits(net, profiles) > 0)
    if not len(matches):
        return []
    return [(float(d[y, x]), (x, y)) for x, y in (pts[0], pts[1 + matches[0]])]


def learn(train, val, seed, net):
    """Use a shared association network and fit the local spot detectors."""
    inspector = Pits.learn(train, val, seed)
    return attach(inspector, train, val, net)


def attach(inspector, train, val, net):
    if inspector is None:
        return None
    pairing = partial(group, net=net)
    limit = SpotReview.calibrate(inspector.model, train, val, pairing)
    return SpotReview(inspector, limit, pairing)


def patches(images, rng, per_image=3):
    out = []
    for im in images:
        h, w = im.shape[:2]
        for _ in range(per_image):
            x, y = rng.integers([0, 0], [w - 95, h - 95])
            out.append(im[y : y + 96, x : x + 96])
    return np.stack(out)
