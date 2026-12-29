"""Localize simulated changes in the length of one member of a healthy set."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


class StripNet(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.context = context
        self.register_buffer("position", torch.arange(width, dtype=torch.float32) + 0.5)
        self.encode = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 16))
        self.decode = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, width))

    def forward(self, x):
        h = self.encode((x[..., None] / len(self.position) - 0.5) * 8)
        rest = h.sum(1, keepdim=True) - h if self.context else torch.zeros_like(h)
        return self.decode(torch.cat([h, rest], -1))


def simulate(pairs, position, batch):
    n, k = pairs.shape
    actual = pairs[torch.randint(n, (batch,))]
    changed = actual.clone()
    row = torch.arange(batch)
    col = torch.randint(k, (batch,))
    donor = actual[row, (col + 1) % k]
    random = torch.randint(1, len(position) + 1, (batch,)).float()
    changed[row, col] = torch.where(
        row % 3 == 0, donor, torch.where(row % 3 == 1, random, actual[row, col])
    )
    label = (position < actual[..., None]) ^ (position < changed[..., None])
    return changed, label.float()


@torch.random.fork_rng(devices=[])
def fit(pairs, width, seed, *, context=True, steps=600):
    torch.manual_seed(seed)
    x = torch.as_tensor(pairs, dtype=torch.float32)
    net = StripNet(width, context)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        changed, label = simulate(x, net.position, 128)
        loss = nn.functional.binary_cross_entropy_with_logits(net(changed), label)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, pairs):
    return net(torch.as_tensor(pairs, dtype=torch.float32)).sigmoid().numpy()


def outline(shape, grid, mask, pattern, mid):
    y = np.flatnonzero(pattern[:, mid])
    result = np.zeros(shape, np.uint8)
    if len(y):
        for i, row in enumerate(mask):
            transitions = np.flatnonzero(np.diff(np.r_[False, row, False]))
            for a, b in transitions.reshape(-1, 2):
                u, v = int(y.min()), int(y.max())
                b = min(b, len(row) - 1)
                corners = grid[i, [u, u, v, v], [a, b, b, a]]
                cv.fillConvexPoly(result, np.int32(np.rint(corners)), 1)
    return result.astype(bool)
