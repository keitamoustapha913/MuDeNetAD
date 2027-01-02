"""Predict each measurement from distant sites that vary with it in healthy images."""

import cv2 as cv
import torch
from torch import nn


def sample(image, side=24):
    def pool(x):
        return torch.from_numpy(cv.resize(x, (side, side), interpolation=cv.INTER_AREA))

    x = image.astype("f")
    color = pool(x)
    texture = (pool(x * x) - color.square()).clamp_min(0).sqrt()
    return torch.cat([color, texture], 2).permute(2, 0, 1).flatten(1)


def links(z, k=8):
    # The target and its surrounding two-cell rim never vote on its own value.
    side = int(z.shape[-1] ** 0.5)
    y, x = torch.arange(side**2) // side, torch.arange(side**2) % side
    allowed = torch.maximum((y[:, None] - y).abs(), (x[:, None] - x).abs()) > 2
    if allowed.sum(1).min() < k:
        raise ValueError("Too few distant sites")
    a = nn.functional.normalize(z.permute(1, 2, 0), dim=-1)
    r = a @ a.transpose(1, 2)
    idx = r.abs().masked_fill(~allowed, -1).topk(k).indices
    return idx, r.gather(2, idx)


def votes(z, idx, r):
    v = z[:, torch.arange(len(idx))[:, None, None], idx] * r
    return torch.stack(
        [
            v.mean(-1),
            v.median(-1).values,
            v.std(-1),
            v[..., 0],
            r.abs().mean(-1).expand_as(z),
            r.abs()[..., 0].expand_as(z),
        ],
        -1,
    )


class Witness:
    def __init__(self, train, seed):
        a, b = train.chunk(2)
        self.center = a.mean(0)
        self.scale = a.std(0).clamp_min(3)
        self.graph = links(self.normalize(a))
        target = self.normalize(b)
        x = votes(target, *self.graph).reshape(-1, 6)
        y = target.flatten()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 1))
            opt = torch.optim.Adam(self.net.parameters(), lr=0.01)
            for _ in range(300):
                ids = torch.randint(len(x), (2048,))
                pred = self.net(x[ids]).flatten()
                loss = (pred - y[ids]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    def normalize(self, x):
        return (x - self.center) / self.scale

    @torch.no_grad()
    def errors(self, data):
        z = self.normalize(data)
        x = votes(z, *self.graph)
        return {
            "local": z,
            "average": z - x[..., 0],
            "learned": z - self.net(x).squeeze(-1),
        }


def heat(error):
    side = int(error.shape[-1] ** 0.5)
    energy = error.square().mean(1).reshape(-1, 1, side, side)
    return nn.functional.avg_pool2d(energy, 3, 1, 1, count_include_pad=False)[:, 0]


def decide(validation, query):
    # Scale by normal site variation before measuring the largest response per photo.
    scale = validation.mean(0).clamp_min(0.1)
    limit = (validation / scale).flatten(1).amax(1).quantile(0.95)
    score = query / scale
    alarm = score.flatten(1).amax(1) > limit
    return (score > (limit * 0.25).clamp_min(1)) & alarm[:, None, None]
