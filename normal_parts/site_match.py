"""Measure whether a familiar patch and its context can share a normal reference."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn


def relationships(ref):
    n, h, w, c = ref.shape
    x = ref.reshape(n, h * w, c).transpose(1, 2, 0).reshape(h * w * c, n)
    cov = (x @ x.T).reshape(h * w, c, h * w, c)
    gram = (cov**2).sum((1, 3))
    norm = np.sqrt(gram.diagonal()).clip(1.0e-6)
    strength = gram / norm[:, None] / norm[None]
    coords = np.indices((h, w)).reshape(2, -1).T
    dist = cdist(coords, coords, "chebyshev")
    # Exclude an entire neighborhood from each candidate context.
    idx = np.argsort(np.where(dist > 2, -strength, np.inf), axis=1)[:, :8]
    if np.any(np.take_along_axis(dist, idx, 1) <= 2):
        raise ValueError("Grid too small for disjoint contexts")
    return idx, np.take_along_axis(strength, idx, 1)


def distances(bank, query):
    center = bank.mean(0)
    scale = bank.std(0).clip(3)
    ref = (bank - center) / scale
    x = (query - center) / scale
    neighbors, weights = relationships(ref)

    def flatten(a):
        return a.reshape(len(a), -1, a.shape[-1]).transpose(1, 0, 2)

    a, b = flatten(ref), flatten(x)
    cov = a.transpose(0, 2, 1) @ a / len(bank)
    inv = np.linalg.inv(cov + 0.05 * np.eye(a.shape[2]))
    values = np.stack(
        [cdist(y, x, "mahalanobis", VI=t) for y, x, t in zip(b, a, inv, strict=True)]
    ).astype("f")
    return values, neighbors, weights


def evidence(d, idx, weights, perm=None):
    """Use a different photo at the target only, keeping every context intact."""
    fields = []
    for target, links, w in zip(d, idx, weights, strict=True):
        if perm is not None:
            target = target[perm]
        near = np.partition(target, (0, 3), axis=1)
        features = [near[:, 0], near[:, 3], target.mean(1)]
        for source in (
            d[links[0]],
            np.average(d[links], axis=0, weights=w.clip(0.001)),
        ):
            i = np.argpartition(source, 7, axis=1)[:, :8]
            conditional = np.take_along_axis(target, i, axis=1)
            gap = (target + source).min(1) - source.min(1) - near[:, 0]
            features.extend(
                [conditional.min(1), conditional.mean(1), gap.clip(0), source.min(1)]
            )
        features.extend([np.full(len(target), w[0]), np.full(len(target), w.mean())])
        fields.append(np.stack(features, axis=1))
    return np.log1p(np.stack(fields, axis=1)).astype("f")


def prepare(train, query):
    split = len(train) * 2 // 3
    held = train[split:]
    d, idx, w = distances(train[:split], np.concatenate([held, query]))
    real = evidence(d, idx, w)
    fake = evidence(d[:, : len(held)], idx, w, np.roll(np.arange(len(held)), 1))
    return (real[: len(held)], fake), real[len(held) :]


def learn(pairs, seed, steps=400):
    real, fake = [
        torch.from_numpy(np.concatenate(z)).flatten(0, 1)
        for z in zip(*pairs, strict=True)
    ]
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(real.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(steps):
            i = torch.randint(len(real), (1024,))
            loss = (
                nn.functional.softplus(net(real[i])).mean()
                + nn.functional.softplus(-net(fake[i])).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def maps(x, models):
    controls = {"local": x[..., 0], "condition": x[..., 7], "gap": x[..., 9]}
    for name, net in models.items():
        controls[name] = (
            nn.functional.softplus(net(torch.from_numpy(x))).squeeze(-1).numpy()
        )
    return controls


def alarms(grid):
    return np.stack(
        [grid.max(1), np.sort(grid, axis=1)[:, -8:].mean(1), grid.mean(1)], axis=1
    )
