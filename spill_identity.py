"""Learn whether the interior of a proposed object resembles a healthy component."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts.site_exposure import discover, downsample, fit
from normal_parts.site_interior import crops


def describe(pixels):
    if not len(pixels):
        raise ValueError("Empty region")
    return np.percentile(pixels, [10, 25, 50, 75, 90], axis=0).astype("f").reshape(-1)


def samples(images, support):
    y, x = np.ogrid[:96, :96]
    middle = (x - 47.5) ** 2 + (y - 47.5) ** 2 < 32**2
    return torch.from_numpy(
        np.stack([describe(c[middle]) for im in images for _, c in crops(im, support)])
    )


@torch.random.fork_rng(devices=[])
def train(bank, seed, steps=650):
    torch.manual_seed(seed)
    mean = bank.mean(0)
    std = bank.std(0).clamp_min(1.0)
    net = nn.Sequential(
        nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        good = bank[torch.randint(len(bank), (256,))]
        # Change color and contrast coherently across all five quantiles.
        offset = torch.randn(256, 1, 3) * 24
        gain = torch.exp(torch.randn(256, 1, 3) * 0.35)
        altered = (
            ((good.view(-1, 5, 3) - 128) * gain + 128 + offset).clamp(0, 255).flatten(1)
        )
        normal, fake = net((torch.cat((good, altered)) - mean) / std).chunk(2)
        loss = F.softplus(normal).mean() + F.softplus(-fake).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval(), mean, std


class Identity:
    def __init__(self, bank, held, seed):
        self.net, self.mean, self.std = train(bank, seed)
        validation = self.score(held)
        self.limits = np.quantile(validation, [0.95, 1]).tolist()

    @classmethod
    def fit(cls, train_images, valid, seed):
        support = discover(fit(downsample(train_images), seed), train_images)
        if support is None:
            return None
        return cls(samples(train_images, support), samples(valid, support), seed)

    @torch.no_grad()
    def score(self, rows):
        return self.net((rows - self.mean) / self.std).flatten().numpy()

    def measure(self, image, region):
        return float(self.score(torch.from_numpy(describe(image[region]))[None])[0])


def proposal(masks):
    active = [mask for mask in masks if mask is not None]
    if len(active) < 2:
        return None
    votes = np.stack(active).sum(0)
    region = votes >= 2
    if not region.any():
        return None
    core = votes == len(masks)
    return region, core, float(core.sum() / (votes > 0).sum())


def accept(original, area, bounds, agreement, whole, core, limits, mode):
    if mode == "appearance":
        return original > 0 and whole > limits[0]
    low, high = bounds
    if high < area < original:
        return True
    if not 0 < original < area < low:
        return False
    return {
        "large": False,
        "expand": True,
        "agreement": agreement > 0.5,
        "whole95": whole > limits[0],
        "whole_max": whole > limits[1],
        "core95": core is not None and core > limits[0],
        "core_max": core is not None and core > limits[1],
    }[mode]
