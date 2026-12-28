"""Learn interchangeable parts by matching complete healthy sets."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def patches(im, points, r):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    row = [
        cv.resize(
            cv.getRectSubPix(gray, (3 * r, 3 * r), tuple(map(float, p))),
            (24, 24),
            interpolation=cv.INTER_AREA,
        )
        for p in points
    ]
    return np.stack(row).astype("f") / 255


def views(x):
    theta = torch.rand(len(x)) * 2 * torch.pi
    c, s = theta.cos(), theta.sin()
    a = torch.stack([c, s, -s, c], 1).view(-1, 2, 2)
    a = a * (0.92 + torch.rand(len(x), 1, 1) * 0.16)
    a = torch.cat([a, 0.12 * torch.rand(len(x), 2, 1) - 0.06], 2)
    return F.grid_sample(
        x,
        F.affine_grid(a, x.shape, align_corners=False),
        padding_mode="reflection",
        align_corners=False,
    )


def normalize(x):
    return (x - x.mean((-1, -2), keepdim=True)) / (0.03 + x.std((-1, -2), keepdim=True))


def fit(crops, seed, shuffle=False, steps=400):
    return fit_shared([crops], seed, shuffle, steps)


def fit_shared(groups, seed, shuffle=False, steps=400):
    """Alternate healthy sets, preserving each collection’s own cardinality."""
    tensors = [torch.from_numpy(crops) for crops in groups]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.SiLU(),
            nn.Linear(32, 8),
            nn.Tanh(),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for step in range(steps):
            x = tensors[step % len(tensors)]
            n, k, h, w = x.shape
            batch = x[torch.randint(n, (24,))].reshape(-1, 1, h, w)
            perm = torch.randperm(len(batch))
            if shuffle:
                batch = batch[perm]
            a, b = net(normalize(views(batch.repeat(2, 1, 1, 1)))).chunk(2)
            z = (a + b) / 2
            # A stable sum across sets, with variation among individual parts.
            sums = z.view(24, k, -1).sum(1)
            loss = (
                sums.var(0).mean() / k
                + (a - b).square().mean()
                + F.relu(0.65 - z.std(0)).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def embed(net, crops):
    n, k, h, w = crops.shape
    x = torch.from_numpy(crops).view(-1, 1, h, w)
    return (
        torch.cat([net(normalize(batch)) for batch in x.split(256)])
        .numpy()
        .reshape(n, k, -1)
    )


def compare(bank, query):
    """Cost with and without requiring unique reference partners."""
    out = []
    k = query.shape[1]
    for q in query:
        d = cdist(bank.reshape(-1, q.shape[-1]), q).reshape(len(bank), k, k)
        nearest = d.min(1).mean(1)
        matched = np.array([a[linear_sum_assignment(a)].mean() for a in d])
        out.append([nearest.mean(), matched.mean(), (matched - nearest).mean()])
    return np.array(out)
