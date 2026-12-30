"""Learn normal opening sizes and follow the outer edge along individual rays."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray, read
from .mobile_spectrum import margins
from .mobile_surround import accessible


def centers(im, roi):
    out = []
    for t in range(50, 181, 20):
        closed = cv.morphologyEx(np.uint8(im > t), cv.MORPH_CLOSE, np.ones((5, 5), "B"))
        contours, _ = cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
        for c in contours:
            if len(c) < 30 or len(c) > 200 or cv.contourArea(c, oriented=True) < 80:
                continue
            (x, y), r = cv.minEnclosingCircle(c)
            if not (
                5 < r < 30
                and roi[round(y), round(x)]
                and cv.contourArea(c) > 2.35 * r * r
            ):
                continue
            if not any(np.hypot(x - a, y - b) < 5 for a, b, _ in out):
                out.append((x, y, r))
    return out


def observe(im, roi):
    angles = np.arange(128) * np.pi / 64
    rays = np.arange(81)[:, None, None] * np.stack([np.cos(angles), np.sin(angles)], 1)
    out = []
    for x, y, r in centers(im, roi):
        z = cv.remap(im, (rays + [x, y]).astype("f"), None, cv.INTER_LINEAR).astype("f")
        step = np.quantile(z[4:] - z[:-4], 0.1, axis=1)
        step[np.abs(np.arange(len(step)) + 2 - r) > 3] = -np.inf
        k = step.argmax()
        if step[k] > 0:
            out.append((int(k + 2), float(step[k]), x, y, z))
    return out


def bounds(samples):
    radii = np.array([r for r, *_ in samples])
    center = np.median(radii)
    spread = max(1, np.median(abs(radii - center)))
    return float(center - 4 * spread), float(center + 4 * spread)


def outer(r, z):
    drop = (z[:-4] - z[4:]).clip(-128, 128).mean(1)
    return int(np.argmax(np.where(np.arange(len(drop)) + 2 > r + 4, drop, -np.inf)) + 2)


def windows(z):
    p = np.pad(z.T, ((0, 0), (6, 6)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(p, 13, axis=1)


@torch.random.fork_rng(devices=[])
def train(samples, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = []
    for r, _, _, _, z in samples:
        edge = outer(r, z)
        if edge < 10 or edge > 70:
            continue
        rays = rng.choice(z.shape[1], 16, replace=False)
        # Each ray supplies a local edge and surrounding distractors.
        drop = z[:-4, rays] - z[4:, rays]
        pos = drop[edge - 5 : edge + 2].argmax(0) + edge - 3
        offsets = np.arange(-6, 7)
        data.append(windows(z)[rays[:, None], pos[:, None] + offsets])
    if not data:
        return None
    x = torch.tensor(np.concatenate(data))
    nn = torch.nn
    model = nn.Sequential(
        nn.Linear(13, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    for _ in range(200):
        batch = x[torch.randint(len(x), (128,))]
        scale = 0.25 + torch.rand(len(batch), 1, 1)
        logits = model((batch - batch.mean(-1, keepdim=True)) * scale / 64).squeeze(-1)
        loss = nn.functional.cross_entropy(logits, torch.full((len(batch),), 6))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def contour(net, z, edge):
    x = torch.tensor(windows(z).copy())
    scores = net((x - x.mean(-1, keepdim=True)) / 64).squeeze(-1).numpy()
    scores = sum(np.roll(scores, j, 0) for j in range(-2, 3)) / 5
    radii = np.arange(z.shape[0])
    penalty = ((radii - edge) / 5) ** 2
    scores[:, abs(radii - edge) > 10] = -np.inf
    return (scores - penalty).argmax(1)


def paint(shape, row, outer_radius):
    r, _, x, y, _ = row
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    dist = (xx - x) ** 2 + (yy - y) ** 2
    if np.ndim(outer_radius):
        angle = np.rint(
            np.arctan2(yy - y, xx - x) * len(outer_radius) / (2 * np.pi)
        ).astype(int)
        outer_radius = outer_radius[angle]
    return (dist >= r**2) & (dist <= outer_radius**2)


def select(rows, lo, hi, small_limit):
    unusual = [
        row for row in rows if row[0] >= hi or (row[0] <= lo and row[1] > small_limit)
    ]
    return max(unusual, key=lambda q: q[1], default=None)


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    spec = discover(np.stack([gray(p) for p in paths[:64]]))
    if spec[0] < 0.6 or spec[1] != 1:
        return None
    small = np.stack([gray(p) for p in paths])

    def load(p):
        return cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)

    raw = [load(p) for p in paths]
    margin = margins(small, raw, spec, radius_scale=2)
    if margin is None:
        return None

    def inspect(im):
        return observe(im, accessible(im, margin))

    samples = [q for im in raw for q in inspect(im)]
    if len(samples) < 12:
        return None
    lo, hi = bounds(samples)
    normal = [q for q in samples if lo < q[0] < hi]
    if len(normal) < 12:
        return None
    held = [
        q
        for path in sorted(root.glob("validation/good/*.png"))
        for q in inspect(load(path))
    ]
    small_limit = max((s for r, s, *_ in samples + held if r <= lo), default=0.0)
    hi = max(hi, 1 + max((q[0] for q in samples + held), default=0))
    nets = [train(normal, s) for s in (42, 7)]
    if any(net is None for net in nets):
        return None
    records = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = load(path)
            row = select(inspect(im), lo, hi, small_limit)
            if row is None:
                continue
            r, s, _, _, z = row
            edge = outer(r, z)
            learned = [contour(net, z, edge) for net in nets]
            masks = [
                paint(im.shape, row, o)
                for o in (edge, edge + 0.5, *[v + 0.5 for v in learned])
            ]
            truth = (
                np.zeros_like(im, bool)
                if group == "good"
                else load_mask(root, group, path, im.shape)
            )
            records[group + "/" + path.stem] = [
                r,
                s,
                edge,
                [bool(np.median(abs(v - edge)) == 0) for v in learned],
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {
        "bounds": [lo, hi],
        "limit": small_limit,
        "examples": len(normal),
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
