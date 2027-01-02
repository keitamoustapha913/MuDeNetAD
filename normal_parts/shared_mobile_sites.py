"""Learn one-to-one spatial assignments for repeated colorful objects in healthy photos."""

from collections import Counter

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def chroma(im):
    return np.ptp(
        cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA), axis=2
    )


def objects(mask):
    _, labels, stats, pts = cv.connectedComponentsWithStats(mask)
    sizes = stats[:, 4]
    keep = np.flatnonzero(sizes >= max(10, 0.35 * sizes[1:].max(initial=0)))
    keep = keep[keep != 0]
    return pts[keep], sizes[keep], labels, keep


def discover(train, valid):
    cut = cv.threshold(np.stack(train).reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    counts = [len(objects((x > cut).astype("B"))[0]) for x in train + valid]
    n, frequency = Counter(counts[: len(train)]).most_common(1)[0]
    matches = counts[len(train) :].count(n)
    return (
        cut,
        n,
        frequency,
        matches,
        n >= 2 and frequency >= 0.8 * len(train) and matches >= 0.8 * len(valid),
    )


def align(groups):
    """Match each healthy set once to each center, allowing arbitrary ordering."""
    centers = groups[0]
    for _ in range(20):
        order = np.stack(
            [linear_sum_assignment(cdist(centers, g, "sqeuclidean"))[1] for g in groups]
        )
        new = groups[np.arange(len(groups))[:, None], order].mean(0)
        if np.allclose(new, centers):
            break
        centers = new
    return centers, order


@torch.random.fork_rng(devices=[])
def partition(x, y, n, seed, steps=600):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, n)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for _ in range(steps):
        ids = torch.randint(len(y), (512,))
        logits = net(x[ids] + torch.randn(512, 2) * 0.008)
        loss = F.cross_entropy(logits, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def grid(shape):
    return np.indices(shape)[::-1].transpose(1, 2, 0).copy()


def learn(train, cut, n, seed):
    good = [objects((im > cut).astype("B")) for im in train]
    good = [row for row in good if len(row[0]) == n]
    pts = np.stack([r[0] for r in good])
    centers, orders = align(pts)
    xy = grid(train[0].shape)
    coords = torch.from_numpy(xy).float()
    coords = (coords - coords.mean((0, 1))) / coords.std((0, 1))
    inputs = []
    targets = []
    for (_, _, labels, ids), order in zip(good, orders, strict=True):
        mapping = np.full(labels.max() + 1, -1)
        mapping[ids[order]] = np.arange(n)
        assigned = mapping[labels]
        inputs.append(coords[assigned >= 0])
        targets.append(torch.from_numpy(assigned[assigned >= 0]))
    net = partition(torch.cat(inputs), torch.cat(targets), n, seed)
    with torch.no_grad():
        neural = net(coords).argmax(-1).numpy()
    nearest = cdist(xy.reshape(-1, 2), centers).argmin(1).reshape(xy.shape[:2])
    return {"nearest": nearest, "neural": neural}


def amounts(mask, assignment):
    return np.bincount(assignment[mask], minlength=int(assignment.max()) + 1)


class Sites:
    def __init__(self, train, valid, assignment, cut):
        self.assignment = assignment
        self.cut = cut
        rows = np.stack([amounts(x > cut, assignment) for x in train + valid])
        self.mass = np.median(rows[: len(train)], 0).clip(min=1)
        ratios = rows / self.mass
        self.lower = np.minimum(0.5, ratios.min(0))
        self.upper = np.maximum(1.5, ratios.max(0))
        stable = ((ratios > 0.5) & (ratios < 1.5)).all(1)
        self.matches = [
            int(s.sum()) for s in (stable[: len(train)], stable[len(train) :])
        ]
        self.active = all(
            h >= 0.8 * len(g) for h, g in zip(self.matches, [train, valid], strict=True)
        )

    def predict(self, x):
        if not self.active:
            return np.zeros_like(x, bool)
        material = x > self.cut
        ratio = amounts(material, self.assignment) / self.mass
        absent = (ratio < self.lower)[self.assignment]
        extra = (ratio > self.upper)[self.assignment] & material
        extra = cv.dilate(extra.astype("B"), np.ones((3, 3), "B")) > 0
        return absent | extra


def route(free, site, appearance, *, mobile, consistent):
    """Choose a mask using only evidence about inventories from normal photos."""
    if mobile:
        return free
    if consistent and site.any():
        return site
    return appearance if appearance.any() else site


def matching_iou(first, second, n):
    """Match arbitrary site IDs by overlap after undoing an image transform."""
    overlap = np.bincount((first * n + second).ravel(), minlength=n * n).reshape(n, n)
    union = overlap.sum(0)[None] + overlap.sum(1)[:, None] - overlap
    iou = overlap / union.clip(min=1)
    return iou[linear_sum_assignment(-iou)]
