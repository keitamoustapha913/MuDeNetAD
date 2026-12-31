"""Compare aligned part ends with normal distributions of channel dominance."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, gray, read
from .mobile_surround import fit_geometry, match


def patch(im, p, d, w):
    # The learned half-resolution length is the full-resolution half-length.
    grid = (
        p
        + (w + np.arange(-39, 26))[:, None] * d
        + np.arange(-27, 28)[:, None, None] * np.array([-d[1], d[0]])
    )
    return cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)


def reference(paths, pairs, lengths, load=read):
    samples = []
    for i, parts in pairs.items():
        im = load(paths[i])
        for (x, y, _, _, angle), w in zip(parts, lengths, strict=True):
            d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
            p = np.array([2 * x, 2 * y])
            ends = [patch(im, p, u, w) for u in (d, -d)]
            samples.append(max(ends, key=lambda e: e[:, 20:].mean()))
    return samples


@torch.random.fork_rng(devices=[])
def train_completion(samples, level, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(samples).mean(-1), dtype=torch.float32)[:, None]
    target = (x > level).float()
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(2, 8, 5, padding=2),
        nn.ReLU(),
        nn.Conv2d(8, 8, 5, padding=4, dilation=2),
        nn.ReLU(),
        nn.Conv2d(8, 1, 3, padding=2, dilation=2),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.006)
    y, z = torch.meshgrid(
        torch.arange(x.shape[-2]), torch.arange(x.shape[-1]), indexing="ij"
    )
    for _ in range(140):
        idx = torch.randint(len(x), (12,))
        pos = torch.rand(4, len(idx), 1, 1, 1)
        dist = ((y - pos[0] * x.shape[-2]) / (9 + pos[1] * 25)) ** 2 + (
            (z - pos[2] * x.shape[-1]) / (8 + pos[3] * 22)
        ) ** 2
        t = target[idx] * (dist < 1)
        sparse = t * (torch.rand_like(t) < 0.1 + 0.65 * torch.rand(len(t), 1, 1, 1))
        pred = model(torch.cat([x[idx] / 128 - 1, sparse], 1))
        loss = nn.functional.binary_cross_entropy_with_logits(pred, t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def votes(z, level):
    x = z.astype("f")
    active = x.mean(-1) > level
    return np.stack(
        [
            (active & (x[..., j] - np.max(np.delete(x, j, axis=-1), axis=-1) > t))
            for j in range(3)
            for t in (0, 3, 6, 12, 24)
        ]
    )


def evidence(z, level, ref):
    v = votes(z, level)
    scores = (v[:, :, :40].sum((1, 2)) + 30) / (ref + 30)
    a = v[scores.argmax()]
    return float(scores.max()), a


def complete(z, a, net):
    inputs = np.stack([z.mean(-1) / 128 - 1, a], 0).astype("f")
    with torch.no_grad():
        mask = net(torch.tensor(inputs[None]))[0, 0].numpy() > 0
    return mask


def hull(mask):
    result = np.zeros_like(mask, "B")
    if mask.any():
        cv.fillConvexPoly(result, cv.convexHull(cv.findNonZero(mask.astype("B"))), 1)
    return result > 0


def project(mask, shape, p, d, w):
    v = np.array([-d[1], d[0]])
    transform = np.column_stack([d, v, p + (w - 39) * d - 27 * v]).astype(np.float64)
    return (
        cv.warpAffine(mask.astype("B"), transform, shape[::-1], flags=cv.INTER_NEAREST)
        > 0
    )


def collect(root):
    fit = fit_geometry(root, radius_scale=2)
    if fit is None:
        return None
    level, lengths, pairs, margin, _, locate, ts, _, _ = fit
    samples = reference(sorted(root.glob("train/good/*.png")), pairs, lengths)
    bank = np.stack([votes(z, level)[:, :, :40].sum((1, 2)) for z in samples])
    ref = np.percentile(bank, 99, axis=0)
    nets = [train_completion(samples, level, s) for s in (42, 7)]
    limit = 0.0
    records = {}
    for g in ("val", *GROUPS):
        folder = root / ("validation/good" if g == "val" else "test/" + g)
        for path in sorted(folder.glob("*.png")):
            im = read(path)
            peaks = locate(gray(path))
            parts = match(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY), ts, level, peaks, margin, lengths
            )
            options = []
            for (quality, p, d), w in zip(parts, lengths, strict=True):
                if quality <= 0.5:
                    continue
                z = patch(im, p, d, w)
                score, a = evidence(z, level, ref)
                options.append((score, a, z, p, d, w))
            if not options:
                continue
            score, a, z, p, d, w = max(options, key=lambda item: item[0])
            if g == "val":
                limit = max(limit, score)
                continue
            if score <= 1.15 * limit:
                continue
            masks = [a, *[complete(z, a, net) for net in nets], hull(a)]
            shape = im.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            records[g + "/" + path.stem] = [
                score,
                int(truth.sum()),
                [count(project(m, shape, p, d, w), truth)[1:] for m in masks],
            ]
    return {"limit": 1.15 * limit, "samples": len(samples), "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
