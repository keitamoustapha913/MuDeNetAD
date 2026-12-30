"""Use a distant material sample to predict normal local appearance and reject level shifts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .variant_extent import discover

METHODS = ("localized", "partial", "filtered", "residual")


def signal(im, z, ref):
    m = z > 2.5
    if not m.any():
        return np.zeros(12)
    d = np.linalg.norm(im[m] - ref, axis=1)
    return np.r_[
        np.percentile(d, [10, 25, 50, 75, 90]),
        im[m].std(0).mean(),
        np.ptp(im[m], axis=1).mean(),
        z.max(),
        m.sum(1).max(),
        m.sum(1).mean(),
        m[-5:].mean(),
        np.ptp(np.where(m)[0]),
    ]


def simulate(x, ids, mu, sd, start, width, seed):
    rng = np.random.default_rng(seed)
    front = start - round(width * 0.08)
    center = x.shape[2] // 2
    h = round(width * 0.3)
    mid = np.s_[center - h : center + h]
    refs = mu[:, start + 4 : start + 10, mid].mean((1, 2))
    xx = np.arange(x.shape[2]) - center
    yy = np.arange(front)[:, None]
    samples = []
    targets = []
    for i, im in enumerate(x):
        j = ids[i]
        for k in range(4):
            u = im[:front].copy()
            if k % 2 == 0:
                y0 = front - rng.uniform(0.15, 1) * width
                a = (np.abs(xx) < width * rng.uniform(0.38, 0.51)) & (
                    yy > y0 + rng.uniform(-0.12, 0.12) * xx
                )
                color = np.clip(refs[j] + rng.normal(0, 0.045, (1, len(xx), 3)), 0, 1)
                w = rng.uniform(0.72, 1.0)
            else:
                y0 = rng.uniform(0.3, 1) * front
                x0 = rng.uniform(-0.35, 0.35) * width
                a = (
                    np.abs(xx - x0 - rng.uniform(-0.4, 0.4) * (yy - y0))
                    < width * rng.uniform(0.06, 0.36)
                ) & (abs(yy - y0) < width * rng.uniform(0.1, 0.55))
                color = rng.uniform(0.1, 1, 3)
                w = rng.uniform(0.35, 1)
            alpha = (
                cv.GaussianBlur(a.astype("f"), (0, 0), rng.uniform(0.5, 2.2))[..., None]
                * w
            )
            u = u * (1 - alpha) + alpha * color
            z = cv.GaussianBlur(
                (np.abs(u - mu[j, :front]) / (sd[j, :front] + 0.035)).max(2),
                (0, 0),
                1.6,
            )
            if z.max() > 3.5:
                samples.append(signal(u, z, refs[j]))
                targets.append(k % 2)
    return np.array(samples), np.array(targets), refs, front


@torch.random.fork_rng(devices=[])
def train(x, ids, mu, sd, start, width, seed):
    samples, targets, refs, front = simulate(x, ids, mu, sd, start, width, seed)
    if len(np.unique(targets)) < 2:
        return None
    torch.manual_seed(seed)
    x = torch.tensor(samples, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    mean = x.mean(0)
    std = x.std(0).clamp_min(0.01)
    x = (x - mean) / std
    net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(300):
        idx = torch.randint(len(y), (128,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[idx] + torch.randn_like(x[idx]) * 0.15).flatten(), y[idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(im, z, j):
        f = torch.tensor(signal(im[:front], z[:front], refs[j]), dtype=x.dtype)
        return float(net((f - mean) / std).sigmoid().item())

    return pred


def components(z, th, peak):
    m = (z > th).astype("uint8")
    n, l, s, _ = cv.connectedComponentsWithStats(m)
    sel = [i for i in range(1, n) if s[i, 4] > 15 and z[l == i].max() > peak]
    return np.isin(l, sel)


def center(im, first, last):
    cols = np.flatnonzero((im[first:last].max(2) > 26).sum(0) > (last - first) * 0.48)
    dx = round((cols.min() + cols.max() + 1) / 2) - im.shape[1] // 2 if len(cols) else 0
    return np.roll(im, -dx, axis=1), int(dx)


def fit(images, val, ids, layout, widths, seed):
    scale = images.shape[1] / 96
    a, b, c, d, _, _, _ = layout
    start, stop, tail, end = [round(i * scale) for i in (a, b, c, d)]
    width = round(widths[a] * scale)
    half = round(0.5 * np.median(widths[c:d]) * scale)
    mid = images.shape[2] // 2
    if (
        width < 12
        or half < width * 0.5
        or mid < half
        or start < width
        or stop - start < 14
    ):
        return None
    lower = np.s_[
        tail + round(0.2 * (end - tail)) : end - round(0.4 * (end - tail)),
        mid - round(width * 0.3) : mid + round(width * 0.3),
    ]
    roi = np.s_[:stop, mid - half : mid + half]

    def prepare(im):
        aligned, dx = center(im, round(0.8 * stop), end)
        return aligned[roi].astype("f") / 255, aligned[lower].mean((0, 1)), dx

    x, colors, _ = zip(*(prepare(im) for im in images))
    x = np.stack(x)
    colors = np.stack(colors)
    groups = np.unique(ids)
    refs = np.stack([colors[ids == j].mean(0) for j in groups])
    mu = np.stack([x[ids == j].mean(0) for j in groups])
    sd = np.stack([x[ids == j].std(0) for j in groups])
    predict = train(x, ids, mu, sd, start, width, seed)
    if predict is None:
        return None
    front = start - round(width * 0.08)

    def measure(im):
        u, color, dx = prepare(im)
        j = np.linalg.norm(refs - color, axis=1).argmin()
        z = cv.GaussianBlur((np.abs(u - mu[j]) / (sd[j] + 0.035)).max(2), (0, 0), 1.6)
        return u, z, j, dx

    border = start + round((stop - start) * 0.68)
    peak = 1.12 * max(float(measure(im)[1][:border].max()) for im in [*images, *val])

    def infer(im):
        u, z, j, dx = measure(im)
        if z[:border].max() <= peak:
            return None
        local = bool(z[:front].max() > peak)
        confidence = predict(u, z, j) if local else 0.0
        m = components(z, 1.4, peak)
        if not m.any():
            return None
        mask = np.zeros(im.shape[:2], "uint8")
        mask[roi] = m
        return local, confidence, np.roll(mask, dx, axis=1)

    return infer, peak, width


def collect(root, seed, train_images=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train_images is None:
        train_images = np.stack([thumbnail(read(p)) for p in paths("train")])
    found = discover(train_images, seed)
    if found is None:
        return None
    score, ids, turns, layout, widths = found

    def load(g):
        if images is not None:
            return images[g]
        batch = []
        for path in paths(g):
            im = np.rot90(read(path), turns)
            scale = 320 / im.shape[0]
            batch.append(
                cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            )
        return np.stack(batch)

    fitted = fit(load("train"), load("val"), ids, layout, widths, seed)
    if fitted is None:
        return None
    infer, peak, width = fitted
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = infer(im)
            if result is None:
                continue
            local, confidence, mask = result
            shape = read(path).shape[:2]
            pred = (
                cv.resize(
                    np.rot90(mask, -turns), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            bound = round(width**2 * pred.size / mask.size)
            records[g + "/" + path.stem] = [
                local,
                confidence,
                bound,
                *count(pred, truth),
            ]
    return {
        "score": score,
        "counts": np.bincount(ids).tolist(),
        "turns": turns,
        "threshold": peak,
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
