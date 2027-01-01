"""Learn whether two noisy outlines originate at the same healthy image region."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.data import read
from spill_spatial import measure, prefer


def regions(image, rng):
    # Threshold a random color projection. Keep both sides of the split.
    gray = cv.normalize(
        image.astype("f") @ rng.standard_normal(3).astype("f"),
        None,
        0,
        255,
        cv.NORM_MINMAX,
        cv.CV_8U,
    )
    _, binary = cv.threshold(cv.GaussianBlur(gray, (5, 5), 0), 0, 1, cv.THRESH_OTSU)
    for mask in (binary, 1 - binary):
        _, labels, stats, centers = cv.connectedComponentsWithStats(mask)
        ids = np.flatnonzero((stats[:, 4] >= 16) & (stats[:, 4] < mask.size / 2))
        ids = ids[ids != 0]
        for i in rng.permutation(ids)[:8]:
            yield labels == i, centers[i], np.sqrt(stats[i, 4] / np.pi)


def pairs(image, rng, jitter=0.5):
    parts = list(regions(image, rng))
    if len(parts) < 2:
        return
    h, w = image.shape[:2]
    for i, (anchor, center, radius) in enumerate(parts):
        # Choose the closest other region, then perturb both possible matches.
        j = min(
            (j for j in range(len(parts)) if j != i),
            key=lambda j: np.linalg.norm(parts[j][1] - center),
        )
        for idx in (i, j):
            mask, c, r = parts[idx]
            scale = np.exp(rng.uniform(-0.7, 0.7))
            transform = cv.getRotationMatrix2D(tuple(c), rng.uniform(-20, 20), scale)
            transform[:, 2] += rng.uniform(-jitter, jitter, 2) * r
            other = (
                cv.warpAffine(
                    mask.astype("B"), transform, (w, h), flags=cv.INTER_NEAREST
                )
                > 0
            )
            shared = int((anchor & other).sum())
            if shared:
                yield [int(anchor.sum()), int(other.sum()), shared, int(idx == i)]


def collect(folder, seed, limit=64, jitter=0.5):
    paths = sorted(folder.glob("*.png"))
    rng = np.random.default_rng(seed)
    return np.array(
        [
            row
            for i in rng.permutation(len(paths))[:limit]
            for row in pairs(read(paths[i], 160), rng, jitter)
        ],
        dtype=np.int64,
    ).reshape(-1, 4)


def features(counts, rich):
    a, b, h = counts.T
    small = np.minimum(a, b)
    if np.any((h < 0) | (h > small) | (small <= 0)):
        raise ValueError("Invalid intersection")
    x = [h / small]
    if rich:
        x.append(h / np.maximum(a, b))
    return torch.tensor(np.stack(x, axis=1), dtype=torch.float32)


@torch.random.fork_rng(devices=[])
def fit(rows, seed, rich=False, steps=400):
    torch.manual_seed(seed)
    x = features(rows[:, :3], rich)
    labels = torch.tensor(rows[:, 3], dtype=torch.float32)
    groups = [torch.where(labels == i)[0] for i in (0, 1)]
    if not all(map(len, groups)):
        raise ValueError("Both classes required")
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02)
    for _ in range(steps):
        ids = torch.cat([g[torch.randint(len(g), (128,))] for g in groups])
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), labels[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def matches(net, counts):
    return (
        net(features(np.asarray(counts), net[0].in_features == 2)).flatten() > 0
    ).numpy()


def review(net, context, image, prior, region):
    if region is None or not prior.any():
        return prior
    if (
        prior.shape != region.shape
        or prior.shape != image.shape[:2]
        or prior.dtype != bool
        or region.dtype != bool
    ):
        raise ValueError("Invalid masks")
    counts = (int(prior.sum()), int(region.sum()), int((prior & region).sum()))
    if not counts[2] or not matches(net, [counts])[0]:
        return prior
    panel = measure(context.nets, context.banks, image, prior, region)
    return region if prefer(*counts, panel) else prior
