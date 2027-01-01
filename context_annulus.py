"""Predict local appearance and expected variation from a ring of neighbors."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def neighbors(bank, i, y, x, radius):
    _, h, w, _ = bank.shape
    offsets = torch.tensor(
        [(a, b) for a in (-radius, 0, radius) for b in (-radius, 0, radius) if a or b]
    )

    def reflect(u, size):
        return size - 1 - (u % (2 * (size - 1)) - (size - 1)).abs()

    return bank[
        i[:, None],
        reflect(y[:, None] + offsets[:, 0], h),
        reflect(x[:, None] + offsets[:, 1], w),
    ].flatten(1)


def residual(net, x, target):
    mean, raw = net(x).chunk(2, -1)
    scale = F.softplus(raw) + 0.025
    return (mean - target).abs(), scale


@torch.random.fork_rng(devices=[])
def fit(train, seed, radius, steps=1200):
    torch.manual_seed(seed)
    mean = train.mean((0, 1, 2))
    std = train.std((0, 1, 2), unbiased=False).clamp_min(0.1)
    bank = (train - mean) / std
    d = bank.shape[-1]
    net = nn.Sequential(
        nn.Linear(8 * d, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 2 * d),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        i, y, x = [torch.randint(n, (512,)) for n in bank.shape[:3]]
        err, s = residual(net, neighbors(bank, i, y, x, radius), bank[i, y, x])
        loss = (err / s + s.log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, std, radius


@torch.no_grad()
def measure(model, bank, y, x):
    net, mean, std, r = model
    i = torch.arange(len(bank)).repeat_interleave(len(y))
    y, x = (torch.as_tensor(z).repeat(len(bank)) for z in (y, x))
    context = neighbors(bank, i, y, x, r).view(-1, 8, len(mean))
    err, s = residual(
        net, ((context - mean) / std).flatten(1), (bank[i, y, x] - mean) / std
    )
    return (
        torch.stack([err.mean(1), (err / s).mean(1), (err / s).amax(1), s.mean(1)], 1)
        .view(len(bank), -1, 4)
        .numpy()
    )


def compare(models, valid, view, mask):
    y, x = np.where(mask)
    out = []
    for m in models:
        a = measure(m, valid, y, x)
        b = measure(m, view[None], y, x)
        out.append(
            np.stack(
                [
                    b.mean(1)[0] / a.mean(1).max(0).clip(1e-6),
                    b.max(1)[0] / a.max((0, 1)).clip(1e-6),
                ]
            )
        )
    return np.stack(out)
