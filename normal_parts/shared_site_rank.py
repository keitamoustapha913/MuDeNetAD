"""Learn whether a normal exterior is visible at either end of a component."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_site_completion import estimates


def ends(region, items):
    """Align corresponding samples on opposite sides by a half turn."""
    if not np.array_equal(region, region[::-1, ::-1]) or region.shape[1] % 2:
        raise ValueError("Expected symmetric exterior at even resolution")
    gray = np.stack([item[1] for item in items]).astype("f")
    y, x = np.where(region)
    distance = int(region.sum(0).max())
    lo = gray[:, np.maximum(y - distance, 0), x]
    hi = gray[:, np.minimum(y + distance, region.shape[0] - 1), x]
    center = gray[:, y, x]
    values = np.stack([center, center - (lo + hi) * 0.5], axis=1) / 128
    left = x < region.shape[1] // 2
    a, b = values[:, :, left], values[:, :, ~left]
    return torch.from_numpy(np.stack([a, b[:, :, ::-1]], 1))


def exchange(x, ids, side, fraction):
    """Replace the distal portion of one end with a different weak end."""
    weak = x[torch.arange(len(x)), side]
    strong = x[torch.arange(len(x)), 1 - side]
    return torch.where(fraction[:, None, :], weak[ids], strong)


@torch.random.fork_rng(devices=[])
def train(model, items, seed, steps=400, guided=False):
    torch.manual_seed(seed)
    region = model[1]
    bank = ends(region, items)
    # The weaker half is a provisional example of the surrounding background.
    side = bank[:, :, 1].mean(-1).argmin(1)
    cols = np.where(region)[1]
    cols = cols[cols < region.shape[1] // 2]
    distance = torch.from_numpy((cols.max() - cols) / max(1, np.ptp(cols))).float()
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(bank[0, 0].numel(), 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(bank), (96,))
        x = bank[ids]
        altered = exchange(
            x,
            torch.randperm(len(x)),
            side[ids],
            distance[None] >= torch.rand(len(x), 1) * 0.7,
        )
        neg = net(altered)
        # One healthy end should explain the object even if the weak-side guess was wrong.
        logits = net(x.flatten(0, 1)).reshape(len(x), 2)
        if guided:
            # Anchor the positive side so that the network cannot solve
            # training by rewarding the untouched background end.
            pos = logits[torch.arange(len(x)), 1 - side[ids]]
        else:
            pos = logits.amax(1)
        loss = F.softplus(neg).mean() + F.softplus(-pos).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def rank(model, nets, items):
    _, near, p = estimates(model, items)
    expected = p["neural"]
    weight = expected**4
    old = (weight * (~near)).sum(1) / np.maximum(weight.sum(1), 1e-8)
    x = ends(model[1], items)
    methods = {"previous": old, "brightness": -x[:, :, 1].mean(-1).amax(1).numpy()}
    for name, net in nets.items():
        scores = net(x.flatten(0, 1)).reshape(len(x), 2)
        methods[name] = -scores.amax(1).numpy()
    return near, expected, methods
