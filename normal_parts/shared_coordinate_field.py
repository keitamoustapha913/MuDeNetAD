"""Estimate the normal distribution of surface measurements from image coordinates."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_texture_consistency import strongest


def coordinates(shape):
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, d) for d in shape), indexing="ij")
    xy = torch.stack([y, x], -1)
    angles = xy[..., None] * (torch.pi * 2 ** torch.arange(7))
    return torch.cat([xy, angles.sin().flatten(-2), angles.cos().flatten(-2)], -1)


def decode(values):
    mean, raw = values.chunk(2, -1)
    return mean, F.softplus(raw) + 0.01


@torch.random.fork_rng(devices=[])
def fit(mean, variance, seed, steps=1200):
    """Minimize expected Gaussian negative log likelihood over normal images."""
    torch.manual_seed(seed)
    coords = coordinates(mean.shape[:2]).flatten(0, 1)
    target = torch.from_numpy(mean).flatten(0, 1)
    spread = torch.from_numpy(variance).flatten(0, 1)
    net = nn.Sequential(
        nn.Linear(coords.shape[1], 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, mean.shape[-1] * 2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(coords), (512,))
        mu, var = decode(net(coords[ids]))
        error = spread[ids] + (target[ids] - mu).square()
        loss = (var.log() + error / var).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return tuple(v.reshape(mean.shape).numpy() for v in decode(net(coords)))


def moments(features):
    count = 0
    for a in features:
        if not count:
            total = np.zeros_like(a, dtype=np.float64)
            square = np.zeros_like(total)
        total += a
        square += a.astype(np.float64) ** 2
        count += 1
    if count < 2:
        raise ValueError("Need at least two normal photos")
    mean = total / count
    var = np.maximum(square / count - mean**2, 0)
    center = mean.mean((0, 1))
    scale = np.sqrt((var + (mean - center) ** 2).mean((0, 1))).clip(min=0.01)
    return tuple(
        v.astype("f") for v in (center, scale, (mean - center) / scale, var / scale**2)
    )


class Field:
    def __init__(self, features, seeds):
        self.center, self.scale, mu, var = moments(features)
        self.refs = {"global": (0, 1), "local": (mu, var + 0.01)}
        for seed in seeds:
            self.refs[f"net{seed}"] = fit(mu, var, seed)

    def maps(self, features):
        z = (features - self.center) / self.scale
        return {
            key: np.mean((z - mu) ** 2 / var, axis=-1)
            for key, (mu, var) in self.refs.items()
        }

    def calibrate(self, valid):
        samples = [self.maps(x) for x in valid]
        self.limits = {}
        for key in self.refs:
            a = np.stack([m[key] for m in samples])
            cut = np.percentile(a, 99)
            limit = max(strongest((v - cut).clip(min=0))[0] for v in a)
            self.limits[key] = cut, limit

    def detect(self, x, shape):
        for key, m in self.maps(x).items():
            cut, limit = self.limits[key]
            score, mask = strongest((m - cut).clip(min=0))
            if score <= limit:
                mask[:] = False
            yield (
                key,
                cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
                > 0,
            )
