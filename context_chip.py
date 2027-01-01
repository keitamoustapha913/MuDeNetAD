"""Learn missing component outlines after partial damage changes the estimated pose."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_cells import restore


def bodies(tiles, threshold):
    crops = []
    for tile in tiles:
        foreground = (np.ptp(tile, axis=2) > threshold).astype("uint8")
        _, labels, stats, _ = cv.connectedComponentsWithStats(foreground)
        if len(stats) == 1:
            crops.append(np.zeros((31, 31), bool))
        else:
            main = 1 + stats[1:, cv.CC_STAT_AREA].argmax()
            crops.append(labels[13:44, 13:44] == main)
    return torch.from_numpy(np.stack(crops)).float()


def damage(x, recenter=True):
    n, _, w = x.shape
    axis = torch.arange(w) - (w - 1) / 2
    y, u = torch.meshgrid(axis, axis, indexing="ij")
    angle = torch.randn(n, 1, 1) * 0.45
    side = torch.sign(torch.randn(n, 1, 1))
    distance = side * u * angle.cos() + y * angle.sin()
    amount = torch.rand(n, 1, 1) * 0.36 + 0.04
    ordered = (
        distance.masked_fill(x == 0, -1000).flatten(1).sort(descending=True).values
    )
    index = (x.sum((1, 2)) * amount.flatten()).long()
    level = ordered[torch.arange(n), index][:, None, None]
    erased = (distance > level) & (x > 0)
    erased[: n // 3] = False
    visible = x - erased.float()
    if not recenter:
        return visible, erased.float()
    mass = visible.sum((1, 2), keepdim=True).clamp_min(1)

    def mean(z):
        return (visible * z).sum((1, 2), keepdim=True) / mass

    cx, cy = mean(u), mean(y)
    dx, dy = u - cx, y - cy
    theta = 0.5 * torch.atan2(2 * mean(dx * dy), mean(dx.square() - dy.square()))
    grid = torch.stack(
        [
            cx + u * theta.cos() - y * theta.sin(),
            cy + u * theta.sin() + y * theta.cos(),
        ],
        -1,
    )
    mixed = F.grid_sample(
        torch.stack([visible, erased.float()], 1),
        grid / ((w - 1) / 2),
        align_corners=True,
    )
    return (mixed[:, 0] > 0.5).float(), mixed[:, 1]


@torch.random.fork_rng(devices=[])
def learn(bank, seed, steps=600, recenter=True):
    torch.manual_seed(seed)
    size = bank[0].numel()
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(size, 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, size),
        nn.Unflatten(1, bank.shape[1:]),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (96,))]
        x[:48] = x[:48].flip(2)
        visible, target = damage(x, recenter)
        loss = F.binary_cross_entropy_with_logits(
            net(visible), target, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def estimates(net, x):
    return torch.cat([net(batch).sigmoid() * (1 - batch) for batch in x.split(128)])


def localize(estimated, limit, sites, shape):
    results = [{}, {}]
    for i in torch.where(estimated.sum((1, 2)) > limit)[0].tolist():
        frame, cell, matrix = sites[i]
        for rows, level in zip(results, (0.35, 0.65), strict=True):
            part = np.zeros((57, 57), bool)
            part[13:44, 13:44] = estimated[i].numpy() > level
            if part.any():
                rows.setdefault(frame, np.zeros(shape, bool))
                rows[frame] |= restore(shape, cell, matrix, part)
    return results
