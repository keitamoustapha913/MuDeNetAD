"""Learn whether background intrusions indicate a broken enclosure."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, gray, read
from .site_enclosure import frame

METHODS = ("depth", "learned")


def geometry(im):
    return frame(cv.cvtColor(im, cv.COLOR_GRAY2BGR))


def depth(im, f):
    o, axes, size = f
    y, x = np.indices(im.shape, dtype="f")
    u, v = axes
    a = (x - o[0]) * u[0] + (y - o[1]) * u[1]
    b = (x - o[0]) * v[0] + (y - o[1]) * v[1]
    return np.minimum.reduce([a, b, size[0] - a, size[1] - b])


def border(im):
    return np.r_[im[:5].ravel(), im[-5:].ravel(), im[:, :5].ravel(), im[:, -5:].ravel()]


def eligible(images):
    frames = [geometry(im) for im in images]
    if any(f is None for f in frames):
        return False
    areas = [f[2].prod() / im.size for im, f in zip(images, frames, strict=True)]
    return min(areas) > 0.25 and max(areas) < 0.9 and np.ptp(areas) < 0.12


def components(m, d, f, margin, high):
    n, l, st, _ = cv.connectedComponentsWithStats(np.uint8(m & (d >= margin)))
    o, axes, size = f
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < 4:
            continue
        v, u = np.where(l[y : y + h, x : x + w] == k)
        u += x
        v += y
        z = d[v, u]
        idx = z.argmax()
        q = (np.array([u[idx], v[idx]]) - o) @ axes.T / size
        vals = [
            np.log1p(a),
            np.log1p(z.max() - margin),
            np.log1p(z.mean() - margin),
            np.log1p((z - high).clip(0).sum()),
            *np.minimum(q, 1 - q),
        ]
        out.append((np.array(vals), v, u))
    return out


def simulate(m, d, f, rng, margin, high):
    o, axes, size = f
    q = rng.random(2) * size
    a = rng.integers(2)
    if rng.random() < 0.8:
        q[a] = rng.choice([0, size[a]]) + rng.uniform(-5, 5)
    pt = (o + q @ axes).round().astype(int)
    xy = (rng.integers(2, 22), rng.integers(2, 22))
    patch = np.zeros(m.shape, "B")
    cv.ellipse(patch, tuple(pt), xy, rng.integers(180).item(), 0, 360, 1, -1)
    parts = components(m | (patch > 0), d, f, margin, high)
    return [row for row, y, x in parts if patch[y, x].sum() >= 6]


@torch.random.fork_rng(devices=[])
def fit(train, neg, seed, margin, high):
    rng = np.random.default_rng(seed)
    pos = [
        row
        for _ in range(3)
        for m, d, f in train
        for row in simulate(m, d, f, rng, margin, high)
    ]
    if not neg or not pos:
        return None
    x = torch.tensor(np.stack(neg + pos), dtype=torch.float32)
    y = (torch.arange(len(x)) >= len(neg)).float()
    mu, sd = x.mean(0), x.std(0).clamp(min=0.01)
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(220):
        loss = nn.functional.binary_cross_entropy_with_logits(
            net((x - mu) / sd)[:, 0], y
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lambda t: (
        net((torch.tensor(t, dtype=torch.float32) - mu) / sd).detach().numpy().ravel()
    )


def observe(im, cut):
    f = geometry(im)
    if f is None:
        return None
    return cv.blur(im, (3, 3)) <= cut, depth(im, f), f


def propose(sample, margin, high, clf, limits):
    m, d, f = sample
    parts = components(m, d, f, margin, high)
    if not parts:
        return None
    inputs = np.stack([v for v, y, x in parts])
    scores = np.column_stack([inputs[:, 3], clf(inputs)])
    if not (scores > limits).any():
        return None
    masks = []
    for active in (scores > limits).T:
        a = np.zeros(m.shape, "B")
        for use, (_, y, x) in zip(active, parts, strict=True):
            if use:
                a[y, x] = 1
        masks.append((cv.dilate(a, np.ones((7, 7), "B")) > 0) & (d >= 1))
    return scores.max(0).tolist(), masks


def fit_normal(train, validation, seed):
    cut = float(np.percentile(np.concatenate([border(im) for im in train]), 95))
    normal = [observe(im, cut) for im in train]
    if any(v is None for v in normal):
        return None
    penetration = [float(np.max(d[m], initial=0)) for m, d, f in normal]
    margin, high = np.rint(np.percentile(penetration, [50, 95])).astype(int).tolist()
    if not 0 < margin < high:
        return None

    def rows(samples):
        return [
            v for m, d, f in samples for v, _, _ in components(m, d, f, margin, high)
        ]

    neg = rows(normal)
    clf = fit(normal, neg, seed, margin, high)
    if clf is None:
        return None
    val = [observe(im, cut) for im in validation]
    healthy = np.stack(neg + rows([s for s in val if s is not None]))
    limits = [float(healthy[:, 3].max()), float(clf(healthy).max()) + 0.1]
    return cut, margin, high, clf, limits


def collect(root, seed, cache=None):
    def load(g, limit=None):
        if cache is not None:
            return cache[g][:limit]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([gray(p) for p in sorted(folder.glob("*.png"))[:limit]])

    if not eligible(load("train", 32)):
        return None
    learned = fit_normal(load("train"), load("val"), seed)
    if learned is None:
        return None
    cut, margin, high, clf, limits = learned
    records = {}
    for g in GROUPS:
        paths = sorted((root / "test" / g).glob("*.png"))
        for path, im in zip(paths, load(g), strict=True):
            sample = observe(im, cut)
            if sample is None:
                continue
            candidate = propose(sample, margin, high, clf, limits)
            if candidate is None:
                continue
            scores, masks = candidate
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            predictions = [
                cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
                > 0
                for mask in masks
            ]
            records[g + "/" + path.stem] = [
                scores,
                int(truth.sum()),
                [count(p, truth)[1:] for p in predictions],
            ]
    return {
        "cut": cut,
        "margin": margin,
        "high": high,
        "limits": limits,
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
