"""Reconstruct the colored body of a discovered component after simulated loss."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_site_completion import estimates, inputs


def erase(x):
    """Remove a random fraction along a line in the aligned crop."""
    batch, side, _ = x.shape
    coord = torch.arange(side)
    axes = torch.randn(batch, 2)
    projection = (
        axes[:, 0, None, None] * coord[:, None] + axes[:, 1, None, None] * coord
    )
    lo = projection.masked_fill(x < 0.5, torch.inf).flatten(1).amin(1)
    hi = projection.masked_fill(x < 0.5, -torch.inf).flatten(1).amax(1)
    fraction = torch.rand(batch) * 0.6
    fraction[::4] = 0
    return x * (projection >= (lo + (hi - lo) * fraction)[:, None, None])


@torch.random.fork_rng(devices=[])
def train(data, seed, steps=400, realign=None):
    torch.manual_seed(seed)
    side = len(data[0][0]) // 2
    x = inputs([item[0] for item in data]).reshape(-1, side, side)
    x = torch.cat([x, x.flip((1, 2))])
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(side**2, 64),
        nn.SiLU(),
        nn.Linear(64, 16),
        nn.SiLU(),
        nn.Linear(16, 64),
        nn.SiLU(),
        nn.Linear(64, side**2),
        nn.Unflatten(1, (side, side)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        target = x[torch.randint(len(x), (64,))]
        observed = erase(target)
        if realign is not None:
            observed, target = realign(observed, target)
        loss = F.binary_cross_entropy_with_logits(net(observed), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), x.mean(0)


@torch.no_grad()
def residuals(model, items):
    net, mean = model
    x = inputs([item[0] for item in items]).reshape(-1, *mean.shape)
    return {
        "average": (x - mean).abs().numpy(),
        "repair": (x - net(x).sigmoid()).abs().numpy(),
    }


def proposals(model, exterior, items):
    near, pred = estimates(exterior, items)[1:]
    expected = pred["neural"]
    weight = expected**4
    score = (weight * (~near)).sum(1) / np.maximum(weight.sum(1), 1e-8)
    region = exterior[1]
    result = {}
    confident = expected > 0.5 * expected.max(1, keepdims=True)
    for name, keep in (
        ("region", np.ones_like(near)),
        ("expected", confident),
        ("previous", confident & ~near),
    ):
        mask = np.zeros((len(items), *region.shape), "B")
        mask[:, region] = keep
        result[name] = (
            score,
            np.stack([cv.dilate(m, np.ones((3, 3), "B")) for m in mask]),
        )
    for name, error in residuals(model, items).items():
        score = np.square(error).sum((1, 2))
        mask = np.stack([cv.resize(e, region.shape[::-1]) > 0.5 for e in error])
        result[name] = score, mask.astype("B")
    return result
