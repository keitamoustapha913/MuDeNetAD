"""One shared model of patch identity, expected location and distant context."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(im, side=32):
    x = (
        cv.resize(im, (4 * side, 4 * side), interpolation=cv.INTER_AREA).astype("f")
        / 128
        - 1
    )
    cells = x.reshape(side, 4, side, 4, 3).transpose(0, 2, 1, 3, 4)
    color = cells.mean((2, 3))
    spread = cells.std((2, 3))
    gray = cells.mean(4)
    texture = [abs(np.diff(gray, axis=i)).mean((2, 3)) for i in (2, 3)]
    return torch.from_numpy(
        np.dstack([color, spread * 4, *[v * 4 for v in texture]]).reshape(
            side * side, 8
        )
    )


def reference(x):
    return x.mean(0), x.std(0, unbiased=False).clamp_min(0.04)


def blocks(x):
    return x.reshape(-1, 4, 8, 4, 8, 8).mean((2, 4)).reshape(-1, 16, 8)


def outside(coarse, idx):
    # Discard the whole 8 by 8 block containing the query patch.
    owner = idx // 256 * 4 + idx % 32 // 8
    return (coarse * (torch.arange(16) != owner[:, None])[:, :, None]).flatten(1)


class Mosaic(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.context = context
        self.encode = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 16))
        self.link = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 16))
        self.decide = nn.Sequential(
            nn.Linear(60, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 3)
        )

    def forward(self, observed, idx, mu, sd, coarse):
        pos = torch.stack([idx // 32, idx % 32], 1) / 32
        spatial = torch.cat([torch.cos(pos * torch.pi * f) for f in (1, 2)], 1)
        identity = self.encode(observed)
        links = (
            self.link(outside(coarse, idx))
            if self.context
            else torch.zeros_like(identity)
        )
        deviation = ((observed - mu) / sd).clamp(-12, 12)
        return self.decide(torch.cat([identity, mu, sd, deviation, spatial, links], 1))


def fit(groups, seed, context=True, steps=2200):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Mosaic(context)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        banks = []
        for x in groups:
            mu, sd = reference(x)
            banks.append((x, mu, sd, blocks((x - mu) / sd)))
        for _ in range(steps):
            x, mu, sd, c = banks[int(torch.randint(len(banks), ()))]
            i = torch.randint(len(x), (256,))
            j = torch.randint(1024, (256,))
            alt = (i + torch.randint(1, len(x), i.shape)) % len(x)
            other = (j + torch.randint(1, 1024, j.shape)) % 1024
            values = torch.cat([x[i, j], x[i, other], x[alt, j]])
            z = model(
                values,
                j.repeat(3),
                mu[j].repeat(3, 1),
                sd[j].repeat(3, 1),
                c[i].repeat(3, 1, 1),
            )
            loss = nn.functional.cross_entropy(
                z, torch.arange(3).repeat_interleave(len(i))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def scores(model, x, ref, shuffle=False):
    mu, sd = ref
    c = blocks((x - mu) / sd)
    if shuffle:
        c = c.roll(1, 0)
    idx = torch.arange(1024)
    maps = []
    for a, b in zip(x, c, strict=True):
        z = model(a, idx, mu, sd, b.expand(1024, -1, -1))
        maps.append((z[:, 1:] - z[:, :1]).T.reshape(2, 32, 32))
    return torch.stack(maps)


def strengths(maps):
    return nn.functional.avg_pool2d(maps, 3, 1, 1, count_include_pad=False)


def masks(maps, limits, shape):
    values = strengths(maps)
    for row in values:
        result = {}
        for i, k in enumerate(("location", "relation")):
            if row[i].max() > limits[i]:
                field = cv.resize(row[i].numpy(), shape[::-1])
                result[k] = field > max(0.0, float(limits[i]) / 2)
        yield result
