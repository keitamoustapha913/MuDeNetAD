"""Learn arrangement of component silhouettes by detecting shuffled cross sections."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_field_regions import resize
from .shared_mobile_sites import chroma, objects
from .shared_site_completion import aligned, inputs
from .shared_site_pose import realign


def scramble(batch):
    """Shuffle occupied columns, leaving area and empty margins unchanged."""
    cols = torch.arange(batch.size(2)).expand(len(batch), -1)
    occupied = batch.amax(1) > 0
    ranks = torch.rand(cols.shape).masked_fill(~occupied, 2).argsort(1)
    order = ranks.gather(1, (occupied.long().cumsum(1) - 1).clamp_min(0))
    return batch.gather(2, torch.where(occupied, order, cols)[:, None].expand_as(batch))


def examples(images, cut, side):
    return inputs(
        [body for im in images for body, _, _ in aligned(im, cut, side)]
    ).reshape(-1, side // 2, side // 2)


def overlap(batch):
    """Overlay two intact silhouettes with independent offsets and orientations."""
    angle = torch.rand(len(batch)) * torch.pi
    theta = batch.new_zeros(len(batch), 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = angle.cos()
    theta[:, 1, 0] = angle.sin()
    theta[:, 0, 1] = -angle.sin()
    theta[:, :, 2] = torch.rand(len(batch), 2) * 0.6 - 0.3
    grid = F.affine_grid(theta, (len(batch), 1, *batch.shape[1:]), align_corners=False)
    other = F.grid_sample(batch.roll(1, 0)[:, None], grid, align_corners=False)[:, 0]
    both = torch.maximum(batch, other)
    return realign(both, both)[0]


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=250, paired=False):
    torch.manual_seed(seed)
    x = torch.cat((x, x.flip((1, 2))))
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(x[0].numel(), 64), nn.SiLU(), nn.Linear(64, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        clean = x[torch.randint(len(x), (64,))]
        edited = scramble(clean)
        if paired:
            clean = torch.cat([clean, overlap(clean[:32])])
        good, bad = net(torch.cat([clean, edited])).split((len(clean), len(edited)))
        loss = F.softplus(good).mean() + F.softplus(-bad).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), x.mean(0)


@torch.no_grad()
def scores(model, x):
    net, mean = model
    return {
        "average": (x - mean).square().mean((1, 2)).numpy(),
        "network": ((net(x) + net(x.flip((1, 2)))) / 2).flatten().numpy(),
    }


def candidates(im, cut, side, count):
    _, _, labels, ids = objects((chroma(im) > cut).astype("B"))
    if len(ids) <= count:
        return None
    return examples([im], cut, side), labels, ids


def select(candidate, model, limits, shape, count):
    """Compare local evidence with requiring the remaining count to be normal."""
    result = {
        key: np.zeros(shape, bool)
        for key in (*limits, *(key + "_count" for key in limits))
    }
    if candidate is None:
        return result
    x, labels, ids = candidate
    values = scores(model, x)
    for key, limit in limits.items():
        chosen = ids[values[key] > limit]
        result[key] = resize(np.isin(labels, chosen), shape)
        if len(ids) - len(chosen) == count:
            result[key + "_count"] = result[key]
    return result
