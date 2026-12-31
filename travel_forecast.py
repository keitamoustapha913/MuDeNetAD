"""Estimate unobserved travel from the distances between extreme normal observations."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from normal_parts.live_mobile import gray
from travel_support import ranks, samples
from vacant_area import interior


def clearances(pos):
    """One minimum distance per photograph and side, in fractions of the silhouette."""
    return np.concatenate([pos.min(1), 1 - pos.max(1)], axis=1).T


def episodes(values, rng, count):
    # Hide the nearest view, then draw additional views without replacement.
    if values.ndim != 2 or values.shape[1] < 12:
        raise ValueError("Too few independent views")
    ordered = np.sort(values, axis=1)
    source = ordered[rng.integers(len(ordered), size=count)]
    keys = rng.random((count, values.shape[1] - 1))
    take = rng.uniform(0.25, 0.95, (count, 1))
    selected = np.where(keys < take, source[:, 1:], np.inf)
    selected[:, :8] = np.where(
        (np.isfinite(selected).sum(1) < 8)[:, None], source[:, 1:9], selected[:, :8]
    )
    nearest = np.sort(selected, axis=1)[:, :8]
    return nearest, nearest[:, 0] - source[:, 0]


def gaps(nearest):
    return np.diff(nearest, axis=1).astype("f")


@torch.random.fork_rng(devices=[])
@torch.enable_grad()
def fit(values, seed, steps=400):
    torch.manual_seed(seed)
    nearest, extra = episodes(values, np.random.default_rng(seed), 4096)
    x = torch.from_numpy(gaps(nearest))
    scale = x.mean().clamp_min(1e-6)
    y = torch.from_numpy(extra.astype("f")) / scale
    x = torch.log1p(x / scale)
    net = nn.Sequential(
        nn.Linear(7, 24),
        nn.SiLU(),
        nn.Linear(24, 16),
        nn.SiLU(),
        nn.Linear(16, 2),
        nn.Softplus(),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    quantiles = torch.tensor([0.5, 0.95])
    for _ in range(steps):
        ids = torch.randint(len(x), (128,))
        error = y[ids, None] - net(x[ids])
        loss = torch.maximum(error * quantiles, error * (quantiles - 1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval(), scale


@torch.no_grad()
def forecast(values, seed):
    # Fit on the other directions only. The network never receives the side name or margin.
    predictions = []
    for i, side in enumerate(values):
        net, scale = fit(np.delete(values, i, axis=0), seed)
        x = torch.from_numpy(gaps(np.sort(side)[None, :8]))
        predictions.append((net(torch.log1p(x / scale)) * scale).numpy()[0])
    return np.stack(predictions)


@dataclass
class Forecast:
    observed: np.ndarray
    extra: np.ndarray

    @classmethod
    def learn(cls, rows, seed):
        pos, _ = samples(rows, 42)
        values = clearances(pos)
        return cls(values.min(1), forecast(values, seed))

    def limits(self):
        return {
            "observed": self.observed,
            "median": np.maximum(0, self.observed - self.extra[:, 0]),
            "upper": np.maximum(0, self.observed - self.extra[:, 1]),
            "reachable": np.where(self.observed <= self.extra[:, 1], 0, self.observed),
        }

    def maps(self, image):
        silhouette = interior(gray(image))
        xy = ranks(silhouette)
        return {
            key: silhouette & ((xy >= v[:2]) & (xy <= 1 - v[2:])).all(-1)
            for key, v in self.limits().items()
        }
