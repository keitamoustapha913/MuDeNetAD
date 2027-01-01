"""Predict a component's orientation from its central appearance alone."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def bodies(tiles, region):
    radius = region[2].start - tiles.shape[2] // 2
    center = tiles.shape[2] // 2
    crop = tiles[
        :, center - radius : center + radius + 1, center - radius : center + radius + 1
    ]
    return torch.from_numpy(np.ptp(crop, axis=-1)).float() / 255


@torch.random.fork_rng(devices=[])
def fit(bank, seed, steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(bank[0].numel(), 48), nn.SiLU(), nn.Linear(48, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (96,))]
        a, b = net(torch.cat([x, x.flip(2)])).chunk(2)
        loss = F.softplus(b - a).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def orient(model, tiles, sites, region):
    x = bodies(tiles, region)
    flip = (model(x) < model(x.flip(2))).flatten().numpy()
    updated = tiles.copy()
    updated[flip] = tiles[flip, :, ::-1]
    positions = []
    for reverse, (frame, cell, matrix) in zip(flip, sites, strict=True):
        if reverse:
            matrix = matrix.copy()
            matrix[0] *= -1
            matrix[0, 2] += tiles.shape[2] - 1
        positions.append((frame, cell, matrix))
    return updated, positions, int(flip.sum())
