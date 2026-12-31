"""Discover shared appearance groups by maximizing information about photo identity."""

import numpy as np
import torch
from torch import nn


def entropy(probability):
    return -(probability * probability.clamp_min(1e-8).log()).sum(-1)


def agreement_loss(probabilities):
    by_image = probabilities.mean(1)
    return entropy(by_image).mean() - entropy(by_image.mean(0))


def fit_groups(data, seed, groups, steps=250):
    if data.ndim != 3 or data.shape[1] < 2 or groups < 2 or not np.isfinite(data).all():
        raise ValueError("Need finite repeated items and at least two groups")
    x = torch.tensor(data, dtype=torch.float32)
    center = x.mean((0, 1))
    scale = x.std((0, 1), unbiased=False).clamp_min(0.001)
    x = (x - center) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(x.shape[-1], 48), nn.SiLU(), nn.Linear(48, groups)
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.01)
        for _ in range(steps):
            z = network(x + 0.04 * torch.randn_like(x)).softmax(-1)
            loss = agreement_loss(z)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict(values):
        v = torch.as_tensor(values, dtype=torch.float32)
        return network((v - center) / scale).argmax(-1).numpy()

    return predict


def mismatch(labels):
    votes = (labels[:, :, None] == labels[:, None, :]).sum(2)
    return votes * 2 <= labels.shape[1]


def select(train, valid, seed, widths=range(2, 7)):
    models = {}
    results = {}
    best = None
    for k in widths:
        pred = fit_groups(train, seed, k)
        models[k] = pred
        a, b = pred(train), pred(valid)
        sizes = np.bincount(b[:, 0], minlength=k)
        p = sizes[sizes > 0] / len(b)
        diversity = float(-np.sum(p * np.log(p)))
        results[k] = {
            "sizes": sizes.tolist(),
            "fit_conflicts": int(mismatch(a).any(1).sum()),
            "valid_conflicts": int(mismatch(b).any(1).sum()),
            "entropy": diversity,
        }
        if len(p) > 1 and not mismatch(b).any():
            candidate = (diversity, -k)
            if best is None or candidate > best:
                best = candidate
    return (None if best is None else -best[1]), models, results
