"""Find a stable population of recurring gradient centers across scales."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .radial import profiles

SCALES = (3, 4, 5, 6, 8, 10, 12, 15, 19, 24, 30, 38)


def derivatives(image):
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (3, 3), 0.7)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    return dx, dy


def gradient(image):
    dx, dy = derivatives(image)
    mag = cv.magnitude(dx, dy)
    y, x = np.where(mag > max(12, np.percentile(mag, 85)))
    return dx.shape, x, y, dx[y, x] / mag[y, x], dy[y, x] / mag[y, x]


def vote_field(edges, radius):
    shape, x, y, u, v = edges
    acc = np.zeros(shape, "f")
    for s in (-radius, radius):
        a, b = np.rint(x + s * u).astype(int), np.rint(y + s * v).astype(int)
        ok = (a >= 0) & (a < shape[1]) & (b >= 0) & (b < shape[0])
        np.add.at(acc, (b[ok], a[ok]), 1)
    return cv.GaussianBlur(acc, (0, 0), max(1, radius * 0.14))


def scan(edges, radius, count=21):
    field = vote_field(edges, radius)
    rows = []
    for _ in range(count):
        _, val, _, (a, b) = cv.minMaxLoc(field)
        rows.append((val, 2 * a + 0.5, 2 * b + 0.5))
        cv.circle(field, (a, b), round(radius * 1.6), -1, -1)
    return np.array(rows)


@dataclass
class Population:
    radius: int
    count: int
    cutoff: float
    separation: float


def choose(responses):
    candidates = []
    for scale, rows in zip(SCALES, responses, strict=True):
        low, high = np.quantile(rows[:, :, 0], [0.05, 0.95], axis=0)
        for k in range(2, len(low)):
            a, b = low[k - 1], high[k]
            if b > 0:
                candidates.append(
                    Population(scale, k, float((a + b) / 2), float(a / b))
                )
    return max(candidates, key=lambda x: x.separation, default=Population(0, 0, 0, 0))


def discover(images):
    bank = [gradient(im) for im in images]
    return choose([np.stack([scan(edges, r) for edges in bank]) for r in SCALES])


def observe(image, population):
    peaks = scan(gradient(image), population.radius, population.count + 3)
    return peaks, profiles(image, peaks, 2 * population.radius)[0]


def partition(features, seed, shuffled=False):
    """Learn a confident two-way split with stable counts in real sets."""
    x = torch.from_numpy(features)
    n, k, d = x.shape
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 1))
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.006)
        for _ in range(300):
            idx = torch.randint(n, (64,))
            batch = x[idx]
            order = torch.randperm(batch.size(0) * k)
            if shuffled:
                batch = batch.reshape(-1, d)[order].reshape_as(batch)
            prob = network(batch + 0.04 * torch.randn_like(batch)).squeeze(-1).sigmoid()
            loss = (
                prob.sum(1).var() / k
                + (prob * (1 - prob)).mean()
                + 2 * (prob.mean() - 0.5).square()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return network.eval()


def analyze(train, val, seed, shuffled=False):
    net = partition(train, seed, shuffled)

    @torch.no_grad()
    def score(data):
        return net(torch.from_numpy(data)).squeeze(-1).sigmoid().numpy()

    labels = score(train) > 0.5
    expected = int(np.bincount(labels.sum(1)).argmax())
    agree = float(np.mean((score(val) > 0.5).sum(1) == expected))
    return net, expected, agree


def support(shape, points, radius):
    area = np.zeros(shape, "uint8")
    cv.fillConvexPoly(area, cv.convexHull(np.int32(points.reshape(-1, 2))), 1)
    return cv.dilate(
        area, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    ).astype(bool)


def presence(features, k, seed):
    """Distinguish the recurring k candidates from weaker lookalikes."""
    x = torch.from_numpy(features)
    n, _, d = x.shape
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 1))
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.006)
        for _ in range(250):
            batch = x[torch.randint(n, (64,))]
            logits = network(batch + 0.04 * torch.randn_like(batch)).squeeze(-1)
            loss = (
                nn.functional.softplus(-logits[:, :k]).mean()
                + nn.functional.softplus(logits[:, k:]).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return network.eval()


def outline(
    pop, region, peaks, active, labels=None, expected=None, include_missing=False
):
    """Mark a surplus at its candidates and a deficit on learned spatial support."""
    k = pop.count
    delta = int(active.sum()) - k
    selected = active if delta > 0 else np.zeros_like(active)
    missing = delta < 0
    if labels is not None and 0 < expected < k and delta >= 0:
        difference = np.bincount(labels[active].astype(int), minlength=2) - [
            k - expected,
            expected,
        ]
        selected = active & (difference[labels.astype(int)] > 0)
        missing = include_missing and np.any(difference < 0)
    mask = region.astype("uint8") if missing else np.zeros_like(region, dtype="uint8")
    for _, u, v in peaks[selected]:
        cv.circle(mask, (round(u), round(v)), 2 * pop.radius, 1, -1)
    return mask.astype(bool)


def qualifies(info, seed):
    """Only trust a split that generalizes to normal validation sets."""
    if info["separation"] <= 1 or info["validation"] < 0.95:
        return False
    expected, rate = info["learn" + str(seed)]
    return (
        0 < expected < info["count"]
        and rate >= 0.95
        and rate > info["shuffle" + str(seed)][1]
    )
