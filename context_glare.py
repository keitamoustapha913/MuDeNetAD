"""Learn the extent of unusually bright neutral material from healthy photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_density import project, select
from context_region import RegionRule


def scales(image):
    value = image.min(2).astype("f") / 255
    return torch.from_numpy(
        np.stack([value, *[cv.blur(value, (w, w)) for w in (3, 7, 15)]], -1)
    )


def brighten(x):
    # A bright patch occupies a smaller fraction of a wider window.
    width = torch.tensor([1.0, 3.0, 7.0, 15.0])
    diameter = 2 ** (torch.rand(len(x), 1) * 4)
    fraction = (diameter / width).square().clamp_max(1)
    strength = torch.rand(len(x), 1) * 0.8 + 0.15
    return x + (1 - x) * strength * fraction


@torch.random.fork_rng(devices=[])
def fit(bank, seed, steps=800):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (1024,))]
        real, fake = net(torch.cat([x, brighten(x)])).chunk(2)
        loss = F.softplus(real).mean() + F.softplus(-fake).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(model, x):
    if model is None:
        return x[:, :, 2].numpy()
    return cv.blur(model(x).squeeze(-1).numpy(), (3, 3))


class BrightReview:
    def __init__(self, model, valid):
        self.model = model
        fields = np.stack([response(model, x) for x in valid])
        self.peak = float(fields.max())
        self.rule = RegionRule(fields, False)

    def options(self, x):
        f = response(self.model, x)
        peak = select(f, self.peak, self.rule.level)
        mass = self.rule.predict(f)
        return peak, mass, peak & mass

    def predict(self, image, shape):
        return project(self.options(scales(image))[-1], shape)
