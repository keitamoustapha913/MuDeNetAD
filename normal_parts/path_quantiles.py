"""Estimate signed path displacement from row count and relative attachment."""

import numpy as np
import torch
from torch import nn


@torch.random.fork_rng(devices=[])
def fit(count, index, values, seed, steps=700, *, tail=0.01):
    # Reflect the entire observation, including its signed displacement.
    count, index, values = (
        np.tile(count, 2),
        np.r_[index, count - 1 - index],
        np.vstack([values, -values]),
    )
    torch.manual_seed(seed)
    x = torch.tensor(
        np.column_stack([count / 5, (index + 0.5) / count]), dtype=torch.float32
    )
    y = torch.tensor(values, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 34)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    if not 0 < tail < 0.5:
        raise ValueError("Invalid quantile tail")
    q = torch.tensor([tail, 1 - tail], dtype=torch.float32)[None, :, None]
    for _ in range(steps):
        err = y[:, None] - net(x).reshape(-1, 2, 17)
        loss = torch.maximum(q * err, (q - 1) * err).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def limits(net, n, i):
    return np.sort(
        net(torch.tensor([n / 5, (i + 0.5) / n], dtype=torch.float32))
        .numpy()
        .reshape(2, 17),
        axis=0,
    )


def outline(o, pts, paths, bounds):
    ends, _, strip = o
    x0, x1 = ends[:, 0]
    y, x = np.indices((160, 320))
    t = np.clip((x - x0) / (x1 - x0), 0, 1)
    mask = np.zeros_like(x, bool)
    for path, (lower, upper) in zip(paths, bounds, strict=True):
        a, b = ends[:, 1:].mean(1) + [p[0][j] for p, j in zip(pts, path, strict=True)]
        line = a + (b - a) * t
        mask |= (
            (x >= x0)
            & (x <= x1)
            & (y >= line + np.interp(t, np.linspace(0, 1, 17), lower))
            & (y <= line + np.interp(t, np.linspace(0, 1, 17), upper))
        )
    start = round(x0) + 6
    mask[:, start : start + strip.shape[1]] |= strip
    return mask
