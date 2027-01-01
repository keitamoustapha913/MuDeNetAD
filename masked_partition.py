"""Learn regions from covariation of patch appearance across good photographs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch
from torch import nn

from masked_inventory import SIDE, unpack
from masked_inventory_check import check


def split(z, ids):
    """Repeatedly bisect along the most variable learned coordinate."""
    if len(ids) == SIDE**2:
        return ids
    features = z[ids]
    axis = features.var(0).argmax()
    a, b = ids[features[:, axis].argsort(stable=True)].chunk(2)
    return torch.cat((split(z, a), split(z, b)))


@torch.random.fork_rng(devices=[])
def learned(data, seed, steps=250):
    torch.manual_seed(seed)
    n = len(data)
    # A row describes a patch position over the training set. Hide complete views.
    x = data.flatten(1, 2).transpose(0, 1).contiguous()
    x = (x - x.mean((0, 1))) / x.std((0, 1)).clamp_min(0.01)
    encoder = nn.Sequential(nn.Linear(n * 6, 64), nn.SiLU(), nn.Linear(64, 16))
    network = nn.Sequential(encoder, nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, n * 6))
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002)
    for _ in range(steps):
        target = x[torch.randint(len(x), (128,))]
        visible = torch.rand(128, n, 1) > 0.25
        pred = network((target * visible).flatten(1)).reshape_as(target)
        loss = (pred - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return split(encoder(x.flatten(1)), torch.arange(len(x)))


def shuffled(data, seed):
    return torch.randperm(
        data.shape[1] * data.shape[2], generator=torch.Generator().manual_seed(seed)
    )


def cohesion(order):
    ids = unpack((order.argsort() // SIDE**2)[None])[0]
    return float(
        torch.cat(
            [(ids[1:] == ids[:-1]).flatten(), (ids[:, 1:] == ids[:, :-1]).flatten()]
        )
        .float()
        .mean()
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode = sys.argv[1]
    partition = {"learned": learned, "shuffled": shuffled}[mode]
    for root in map(Path, sys.argv[3:]):
        values = []

        def record(data, seed, values=values):
            order = partition(data, seed)
            values.append(cohesion(order))
            return order

        result = check(root, int(sys.argv[2]), partition=record)
        print(json.dumps([mode, values[0], result], allow_nan=False), flush=True)
