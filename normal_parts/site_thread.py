"""Learn line context from simulated insertions across normal collections."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import load_normals, read
from .region_lines import bundles
from .site_filament import describe, length, reference_lines, segments


def insert(im, rng):
    h, w = im.shape[:2]
    angle = rng.uniform(0, np.pi)
    d = np.array([np.cos(angle), np.sin(angle)]) * rng.uniform(24, min(w, h) / 4)
    c = rng.uniform(abs(d) + 4, [w, h] - abs(d) - 4)
    ends = np.int32([c - d, c + d])
    width = int(rng.integers(2, 8))
    color = rng.integers(20, 236, 3).tolist()
    overlay = im.copy()
    cv.line(overlay, *ends, color, width, cv.LINE_AA)
    if rng.random() < 0.7:
        shine = np.clip(np.array(color) + rng.integers(-80, 81), 0, 255).tolist()
        cv.line(overlay, *ends, shine, max(1, width // 3), cv.LINE_AA)
    strength = rng.uniform(0.65, 1)
    return cv.addWeighted(overlay, strength, im, 1 - strength, 0), ends, width


def examples(im, ref, rng):
    alt, ends, width = insert(im, rng)
    a = segments(alt)
    return describe(alt, a, ref)[matching(a, ends, width)]


def matching(a, ends, width):
    """Identify edges aligned with a known synthetic insertion."""
    delta = ends[1] - ends[0]
    span = np.linalg.norm(delta)
    u = delta / span
    rel = a.reshape(-1, 2, 2) - ends[0]
    along = rel @ u
    across = rel @ np.array([-u[1], u[0]])
    return (
        (abs(across).max(1) < width / 2 + 3)
        & (along.min(1) > -5)
        & (along.max(1) < span + 5)
        & (np.ptp(along, axis=1) > 0.98 * length(a))
    )


def collect(root):
    return collect_images(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )


def collect_images(train, validation):
    """Reuse the healthy arrays loaded by the standalone pipeline."""
    lines = [segments(im) for im in train]
    ref = reference_lines(lines, train.shape[1:3])
    base = np.concatenate(
        [describe(im, a, ref) for im, a in zip(train, lines, strict=True)]
    )
    rng = np.random.default_rng(42)
    fake = np.concatenate([examples(im, ref, rng) for im in train[::2]])
    val = np.concatenate([describe(im, segments(im), ref) for im in validation])
    return base, fake, val, ref


def query(root, ref):
    result = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        a = segments(im)
        result[p.parent.name + "/" + p.stem] = (a, describe(im, a, ref))
    return result


def fit(records, seed, columns=(0, 1, 2, 3, 4, 5)):
    good = np.concatenate([a[0] for a in records])
    fake = np.concatenate([a[1] for a in records])
    if min(len(good), len(fake)) == 0:
        raise ValueError("No line training examples")

    def log(x):
        return np.log(x + [1, 1, 1, 1, 0.005, 1])[:, columns]

    obs = log(good)
    mu = obs.mean(0)
    sd = obs.std(0).clip(0.1)

    def inp(x):
        return torch.tensor((log(x) - mu) / sd, dtype=torch.float32)

    natural = inp(good)
    altered = inp(fake)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(len(columns), 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
            nn.Flatten(0),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(650):
            x = natural[torch.randint(len(natural), (512,))]
            y = altered[torch.randint(len(altered), (128,))]
            scores = net(torch.cat([x, y]))
            loss = nn.functional.softplus(
                torch.cat([scores[:512], -scores[512:]])
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def response(x):
        with torch.no_grad():
            return net(inp(x)).numpy()

    return response


def calibrate(net, record):
    good, _, val, _ = record
    return max(0.0, net(good).max(initial=0), net(val).max(initial=0))


def paired(net, a, x):
    scores = net(x)
    high = np.flatnonzero(scores > 0)
    out = np.zeros(len(a), "f")
    if len(high) > 1:
        near = bundles(a[high].reshape(-1, 2, 2))[1]
        np.fill_diagonal(near, False)
        best = (near * scores[high]).max(1)
        out[high] = np.where(best > 0, (scores[high] + best) / 2, 0)
    return out


def trace(a, j, shape, scores):
    start = a[j, :2]
    u = (a[j, 2:] - start) / length(a)[j]
    lines = a.reshape(-1, 2, 2)
    side = np.array([-u[1], u[0]])
    lateral = (lines - start) @ side
    ids = (
        (np.abs(lateral).max(1) < 8)
        & (np.abs((lines[:, 1] - lines[:, 0]) @ u) > 0.985 * length(a))
        & (scores > 0)
    )
    graph = bundles(lines[ids])[1]
    graph = graph | graph.T
    selected = np.flatnonzero(ids) == j
    while True:
        expanded = selected | graph[selected].any(0)
        if np.array_equal(expanded, selected):
            break
        selected = expanded
    pts = lines[ids][selected].reshape(-1, 2)
    center = pts.mean(0)
    dr = cv.fitLine(pts, cv.DIST_L2, 0, 0.01, 0.01).reshape(-1)[:2]
    normal = np.array([-dr[1], dr[0]])
    across = (pts - center) @ normal
    along = (pts - center) @ dr
    left, right = np.percentile(across, [10, 90]) + np.array([-1.0, 1.0])
    lo, hi = along.min() - (right - left), along.max() + (right - left)
    y, x = np.ogrid[: shape[0], : shape[1]]
    q = (x - center[0]) * dr[0] + (y - center[1]) * dr[1]
    p = (x - center[0]) * normal[0] + (y - center[1]) * normal[1]
    return (q >= lo) & (q <= hi) & (p >= left) & (p <= right)


def propose(net, limit, lines, x, shape, *, single=False):
    if len(lines):
        scores = net(x) if single else paired(net, lines, x)
        if scores.max() > limit:
            return trace(lines, scores.argmax(), shape, scores)
    return np.zeros(shape, bool)


def inspect(net, limit, ref, im, previous):
    if previous.any():
        return previous
    a = segments(im)
    return propose(net, limit, a, describe(im, a, ref), im.shape[:2])


NAMES = ("thread_no_context", "thread_single", "thread_paired")


def shared(records, seed):
    """Fit once across all healthy collections, with per-collection calibration."""
    rows = list(records.values())
    pooled = fit(rows, seed)
    reduced = fit(rows, seed, (0, 2, 3, 5))
    return {
        key: (row[3], reduced, calibrate(reduced, row), pooled, calibrate(pooled, row))
        for key, row in records.items()
    }


def options(model, image, prior):
    if prior.any():
        return [prior] * len(NAMES)
    ref, reduced, reduced_limit, net, limit = model
    lines = segments(image)
    features = describe(image, lines, ref)
    return [
        propose(reduced, reduced_limit, lines, features, prior.shape),
        propose(net, limit, lines, features, prior.shape, single=True),
        propose(net, limit, lines, features, prior.shape),
    ]
