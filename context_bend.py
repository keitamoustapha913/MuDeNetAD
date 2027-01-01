"""Learn local deformation from partial rotations of healthy components."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_cells import restore


def patches(tiles, region):
    _, y, x = region
    radius = x.stop - x.start
    center = (y.start + y.stop) // 2
    rows = slice(max(center - radius, 0), center + radius + 1)
    return torch.from_numpy(tiles[:, rows, x].copy()).float().mean(-1) / 64 - 0.5, rows


def bend(batch, angle, pivot):
    _, h, w = batch.shape
    y, x = torch.meshgrid(
        torch.arange(h) - (h - 1) / 2, torch.arange(w).float(), indexing="ij"
    )
    a = angle[:, None, None]
    d = x - pivot[:, None, None]
    u = d * a.cos() + y * a.sin()
    v = y * a.cos() - d * a.sin()
    grid = torch.stack(
        [(u + pivot[:, None, None]) * 2 / (w - 1) - 1, v * 2 / (h - 1)], -1
    )
    rotated = F.grid_sample(
        batch[:, None], grid, align_corners=True, padding_mode="border"
    )[:, 0]
    return torch.where(d >= 0, rotated, batch)


@torch.random.fork_rng(devices=[])
def learn(bank, seed, steps=400):
    torch.manual_seed(seed)
    _, h, w = bank.shape
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 12, 3, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear((h // 2) * (w // 2) * 12, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (48,))]
        angle = (0.35 + torch.rand(len(x)) * 0.95) * torch.sign(torch.randn(len(x)))
        z = bend(x, angle, torch.randint(w // 2, (len(x),)))
        a, b = net(torch.cat([x, z])[:, None]).chunk(2)
        loss = F.softplus(a).mean() + F.softplus(-b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, bank):
    return torch.cat([net(x[:, None]) for x in bank.split(128)]).flatten().numpy()


def predict(net, valid, test, sites, region, rows, shape, cutoff):
    limit = float(scores(net, valid).max())
    mask, _, cols = region
    out = [{}, {}]
    for i in np.flatnonzero(scores(net, test) > limit):
        frame, cell, matrix = sites[i]
        observed = np.zeros_like(mask)
        observed[rows, cols] = test[i].numpy() * 64 + 32 > cutoff
        for result, proposal in zip(out, [observed, observed | mask], strict=True):
            result.setdefault(frame, np.zeros(shape, bool))
            result[frame] |= restore(shape, cell, matrix, proposal)
    return limit, out


def ridge(bank):
    field = bank[:, None]
    return (field - F.avg_pool2d(field, 7, 1, 3, count_include_pad=False))[:, 0].clamp(
        0, 0.65
    )


class BendReview:
    """Require both views to warn on the same aligned component."""

    def __init__(self, bank, valid, region, rows, shape, cutoff, seed):
        self.region, self.rows, self.shape, self.cutoff = region, rows, shape, cutoff
        self.raw = learn(bank, seed)
        self.high = learn(ridge(bank), seed)
        self.limits = [
            float(scores(self.raw, valid).max()),
            float(scores(self.high, ridge(valid)).max()),
        ]

    def predict(self, test, sites):
        a, b = self.limits
        indices = np.flatnonzero(
            (scores(self.raw, test) > a) & (scores(self.high, ridge(test)) > b)
        )
        out = {}
        mask, _, cols = self.region
        for i in indices:
            frame, cell, matrix = sites[i]
            proposal = mask.copy()
            proposal[self.rows, cols] |= test[i].numpy() * 64 + 32 > self.cutoff
            out.setdefault(frame, np.zeros(self.shape, bool))
            out[frame] |= restore(self.shape, cell, matrix, proposal)
        return out
