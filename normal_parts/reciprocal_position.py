"""Learn a shared relative position by agreement across healthy paired views."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def columns(grid, axis):
    """Describe each half from outside to inside in the discovered orientation."""
    if axis:
        grid = grid.swapaxes(1, 2)
    c = grid.max(3).astype("f") - grid.min(3)
    w = np.maximum(c - 32, 0) ** 2
    y = np.arange(c.shape[1], dtype="f")[None, :, None]
    n = c.shape[2] // 2

    def halves(m):
        return np.stack([m[:, :n], m[:, ::-1][:, :n]], 1)

    mass = halves(w.sum(1))
    center = halves((w * y).sum(1) / w.sum(1).clip(1))
    x = np.arange(n, dtype="f")
    origin = (mass * x).sum(2, keepdims=True) / mass.sum(2, keepdims=True).clip(1)
    return torch.tensor(
        np.stack([(x - origin) / (n / 4), np.log1p(mass / 1e4), center], 3)
    )


def read(net, x):
    logits = net(x[:, :, :, :2]).masked_fill(x[:, :, :, 1:2] == 0, -100)
    weights = logits.softmax(2)
    points = (weights * x[:, :, :, 2:]).sum(2)
    coords = (weights * torch.arange(x.shape[2])[None, None, :, None]).sum(2)
    return points, coords


@dataclass
class Position:
    net: nn.Module
    axis: int
    outer: int
    limit: float

    @torch.no_grad()
    def measure(self, grid):
        y, x = read(self.net, columns(grid, self.axis))
        inner = 1 - self.outer
        offset = y[:, :, inner] - y[:, :, self.outer]
        score = (offset[:, 0] - offset[:, 1]).abs()
        return (
            score.numpy(),
            x[:, :, inner].numpy(),
            y[:, :, self.outer].numpy(),
            offset.numpy(),
        )

    def masks(self, grid):
        score, bounds, base, delta = self.measure(grid)
        h, w = grid.shape[1:3]
        if self.axis:
            h, w = w, h
        y, x = np.indices((h, w))
        lo = bounds[:, 0, None, None]
        hi = w - 1 - bounds[:, 1, None, None]
        u = (x - lo) / np.maximum(hi - lo, 1)
        line = base[:, 0, None, None] * (1 - u) + base[:, 1, None, None] * u
        lower = delta.min(1)[:, None, None] - self.limit
        upper = delta.max(1)[:, None, None] + self.limit
        mask = (x >= lo) & (x <= hi) & (y - line >= lower) & (y - line <= upper)
        mask &= score[:, None, None] > self.limit
        return mask.transpose(0, 2, 1) if self.axis else mask


def fit(train, val, axis, seed, steps=250, *, shuffle=False):
    x = columns(train, axis)
    frequent = (x[:, :, :, 1] > 0).float().mean(0) > 0.9
    if not frequent.any():
        return None
    scale = x[:, :, :, 2].std(0)[frequent].median()
    if scale <= 0:
        return None
    if shuffle:
        x[:, 1] = x[:, 1].roll(1, dims=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2))
        opt = torch.optim.Adam(net.parameters(), lr=0.025)
        for _ in range(steps):
            points, _ = read(net, x)
            d = points[:, :, 1] - points[:, :, 0]
            agreement = (
                d[:, 0] - d[:, 1]
            ).square().mean() / d.square().mean().clamp_min(0.01)
            loss = agreement + 0.02 * (d.std() - scale) ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            _, coords = read(net, x)
            outer = int(coords.mean((0, 1)).argmin())
            model = Position(net, axis, outer, 0.0)
            model.limit = max(float(model.measure(t)[0].max()) for t in (train, val))
            return model
