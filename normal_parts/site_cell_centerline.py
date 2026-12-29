"""Predict an extension's normal centerline from a short view of its base."""

import numpy as np
import torch
from torch import nn


def targets(train):
    b, _, r = train.astype("f").transpose(3, 0, 1, 2)
    val = (
        np.clip((r - b - 10) / 26, 0, 1)
        * np.clip((r - 42) / 35, 0, 1)
        * np.clip((125 - r + b) / 35, 0, 1)
    )
    val *= np.clip((140 - b) / 40, 0, 1)
    # Keep long, well-supported ridges and measure their transverse offsets.
    z = val[:, 20:35, 12:44]
    ok = (z.max(1) > 0.55).sum(1) > 25
    z = z[ok]
    y = (z * np.arange(-7, 8)[None, :, None]).sum(1) / np.maximum(z.sum(1), 0.01)
    d = np.median(y.reshape(-1, 4, 8), axis=2)
    return ok, d


def inputs(a):
    # Hide the distal portion of the point even when it is present.
    b, _, r = a[:, 9:46, :16].astype("f").transpose(3, 0, 1, 2)
    return torch.tensor(
        np.stack(
            (
                np.clip((r - b - 10) / 40, 0, 1),
                np.clip((r - 35) / 100, 0, 1),
                np.clip((r - b - 10) / 40, 0, 1) * (r - b < 120),
            ),
            1,
        ).copy()
    )


@torch.random.fork_rng(devices=[])
def fit(train, seed, steps=280):
    torch.manual_seed(seed)
    ok, d = targets(train)
    if ok.sum() < 32:
        return None
    x = inputs(train[ok])
    y = torch.tensor(d).float()
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(480, 4),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (32,))
        inp = x[ids]
        target = y[ids]
        z = net(torch.cat([inp, inp.flip(2)]))
        loss = nn.functional.smooth_l1_loss(z, torch.cat([target, -target]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def estimate(net, patches):
    a = inputs(patches)
    return ((net(a) - net(a.flip(2))) / 2).numpy()


def offsets(net, patch, extent):
    # End patches start 12 samples from the component center. The four
    # eight-column target windows begin at patch column 12.
    values = estimate(net, patch[None])[0]
    return np.interp(np.arange(22, extent), 27.5 + 8 * np.arange(4), values)
