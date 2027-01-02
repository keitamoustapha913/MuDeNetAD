"""Recover the expected pair among distractors using normal region measurements."""

from itertools import combinations

import cv2 as cv
import numpy as np
import torch
from torch import nn


def candidates(mask, x, k):
    opened = cv.morphologyEx(mask.astype("B"), cv.MORPH_OPEN, np.ones((k, k), "B"))
    _, labels, stats, centers = cv.connectedComponentsWithStats(opened)
    ids = np.argsort(-stats[1:, 4], kind="stable") + 1
    ids = ids[stats[ids, 4] >= k * k]
    if not len(ids):
        return labels, ids, np.empty((0, 6))
    scale = np.array(x.shape[::-1])
    colors = np.bincount(labels.ravel(), weights=x.ravel())[ids] / stats[ids, 4]
    desc = np.column_stack(
        [
            centers[ids] / scale,
            stats[ids, 2:4] / scale,
            stats[ids, 4] / x.size,
            colors / 255,
        ]
    )
    return labels, ids, desc


def distractors(pairs, seed, repeats=8):
    """Add an independently placed measurement drawn from a different photo."""
    rng = np.random.default_rng(seed)
    result = []
    for i, base in enumerate(pairs):
        for _ in range(repeats):
            j = (i + rng.integers(1, len(pairs))) % len(pairs)
            copy = pairs[j][rng.integers(2)].copy()
            half = copy[2:4] / 2
            copy[:2] = rng.uniform(half, 1 - half)
            result.append(np.vstack([base, copy]))
    return np.stack(result)


def describe(groups):
    choices = np.array(list(combinations(range(groups.shape[1]), 2)))
    a, b = groups[:, choices[:, 0]], groups[:, choices[:, 1]]
    return np.concatenate([(a + b) / 2, abs(a - b)], axis=-1), choices


@torch.random.fork_rng(devices=[])
def fit(groups, seed, shuffle=False):
    torch.manual_seed(seed)
    x = torch.tensor(describe(groups)[0], dtype=torch.float32)
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.001)
    z = (x - mean) / scale
    net = nn.Sequential(nn.Linear(z.shape[-1], 32), nn.SiLU(), nn.Linear(32, 1))
    target = torch.zeros(len(x), dtype=torch.long)
    if shuffle:
        target = torch.randint(x.shape[1], (len(x),))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(300):
        loss = nn.functional.cross_entropy(net(z).squeeze(-1), target)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def rank(features):
        return (
            net((torch.tensor(features, dtype=torch.float32) - mean) / scale)
            .squeeze(-1)
            .numpy()
        )

    return rank


def size(features):
    return features[..., 4]


def separation(features):
    return np.linalg.norm(features[..., 6:8], axis=-1)


def residual(labels, ids, desc, rank):
    f, pairs = describe(desc[None])
    chosen = pairs[rank(f)[0].argmax()]
    remaining = np.delete(ids, chosen)
    return np.isin(labels, remaining)


class Surplus:
    def __init__(self, images, xs, n, body, links, seed):
        self.body = body
        self.methods = {}
        self.controls = {}
        if not body.active or not links.checks:
            return
        self.k = 2 * int(np.ceil(links.width / 2)) + 1
        groups = [
            candidates(body.predict(im), x, self.k)[2]
            for im, x in zip(images, xs, strict=True)
        ]
        self.limit = max((g[2, 4] for g in groups if len(g) >= 3), default=0.0)
        batches = [
            [g[:2] for g in split if len(g) >= 2 and g[1, 4] > self.limit]
            for split in (groups[:n], groups[n:])
        ]
        if any(
            len(part) < max(2, 0.8 * total)
            for part, total in zip(batches, (n, len(xs) - n), strict=True)
        ):
            return
        train = distractors(batches[0], seed)
        valid = distractors(batches[1], seed + 1)
        features, _ = describe(valid)
        self.methods = {
            "largest_pair": size,
            "distant_pair": separation,
            "random_pair": fit(train, seed, True),
            "neural_pair": fit(train, seed),
        }
        for name, rank in self.methods.items():
            score = rank(features)
            self.controls[name] = (
                int((score[:, 0] > score[:, 1:].max(1)).sum()),
                len(valid),
            )

    def combine(self, prior, proposal):
        """Keep previous explanations, optionally allowing noise above calibration."""
        filled = prior if prior.any() else proposal
        return {
            "fill_empty": filled,
            "margin": filled if filled.mean() > 1.5 * self.limit else prior,
        }

    def locate(self, im, x):
        if not self.methods:
            return {}
        labels, ids, desc = candidates(self.body.predict(im), x, self.k)
        keep = desc[:, 4] > self.limit
        if keep.sum() < 3:
            return dict.fromkeys(self.methods)
        return {
            name: residual(labels, ids[keep], desc[keep], rank)
            for name, rank in self.methods.items()
        }
