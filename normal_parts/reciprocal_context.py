"""Learn how far a pair extends by predicting each part and its surroundings."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def pixels(grid):
    a = torch.as_tensor(np.ascontiguousarray(grid), dtype=torch.float32).reshape(
        len(grid), -1, 3
    )
    return (a - a.mean(2, keepdim=True)).transpose(1, 2).contiguous()


def distances(parts):
    centers = np.stack([np.argwhere(p).mean(0) for p in parts])
    xy = np.indices(parts[0].shape).reshape(2, -1).T
    dist = np.linalg.norm(xy[:, None] - centers, axis=2)
    return torch.tensor(dist, dtype=torch.float32), float(
        np.linalg.norm(centers[0] - centers[1]) / 2
    )


def partition(dist, radius):
    weights = (radius - dist).sigmoid()
    return torch.cat([weights, (1 - weights.sum(1, keepdim=True)).clamp_min(0)], 1)


def pool(data, weights):
    return (
        (data.flatten(0, 1) @ weights).reshape(-1, 3, weights.shape[1]).transpose(1, 2)
    )


def network(n):
    return nn.Sequential(nn.Linear(3 * n, 24), nn.SiLU(), nn.Linear(24, 3 * n))


def predict(net, x):
    n = x.shape[1]
    masked = x[:, None] * (1 - torch.eye(n)[None, :, :, None])
    result = net(masked.reshape(-1, 3 * n)).reshape(-1, n, n, 3)
    return result[:, range(n), range(n)]


def extent(data, parts, seed, steps=250):
    dist, limit = distances(parts)
    initial = float(np.sqrt(np.mean([p.sum() for p in parts]) / np.pi))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = network(3)
        radius = nn.Parameter(torch.tensor(min(initial, limit)))
        opt = torch.optim.Adam(
            [{"params": net.parameters(), "lr": 0.01}, {"params": [radius], "lr": 0.15}]
        )
        for _ in range(steps):
            raw = pool(data, partition(dist, radius))
            x = (raw - raw.mean(0)) / raw.std(0).clamp_min(1)
            loss = (predict(net, x) - x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                radius.clamp_(min(1.0, limit), limit)
        return radius.item(), partition(dist, radius.detach())


@dataclass
class Context:
    weights: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor
    net: nn.Module

    @torch.no_grad()
    def errors(self, grid):
        x = (pool(pixels(grid), self.weights) - self.mean) / self.scale
        return (predict(self.net, x) - x).square().mean(2).numpy()


def fit(data, weights, seed, steps=150):
    """Refit at fixed scale so the controls receive the same prediction budget."""
    raw = pool(data, weights)
    mean, scale = raw.mean(0), raw.std(0, unbiased=False).clamp_min(1)
    x = (raw - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = network(x.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(steps):
            loss = (predict(net, x) - x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return Context(weights, mean, scale, net)
