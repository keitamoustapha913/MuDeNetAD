"""Learn foreign regions from synthetic occlusions of healthy cells."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_cells import discover
from context_pairs import cells
from context_unmix import crops


def occlude(x, donor, cutoff):
    n, _, h, w = x.shape
    scale = (donor[:, 0] > cutoff).float().sum((1, 2)).sqrt()[:, None, None]
    angle = torch.rand(n, 1, 1) * torch.pi
    y, u = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    dx = u - torch.rand(n, 1, 1) * w
    dy = y - torch.rand(n, 1, 1) * h
    ratio = 1 + 2 * torch.rand(n, 1, 1)
    radius = scale * (0.3 + 0.4 * torch.rand(n, 1, 1))
    a = (dx * angle.cos() + dy * angle.sin()).abs() / ratio
    b = (dy * angle.cos() - dx * angle.sin()).abs() * ratio
    target = ((a < radius) & (b < radius))[:, None]
    peak = donor.flatten(2).amax(2)[:, :, None, None]
    tone = peak * (0.2 + 0.8 * torch.rand(n, 1, 1, 1))
    noise = torch.randn(n, 1, h, w) * torch.rand(n, 1, 1, 1) * 0.15
    patch = (tone + noise).clamp(0, 1)
    return torch.where(target, patch, x), target.float()


@torch.random.fork_rng(devices=[])
def learn(bank, cutoff, seed, steps=650):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(2, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        x, y = bank[torch.randint(len(bank), (2, 24))]
        z, target = occlude(x, y, cutoff)
        batch = torch.cat((z, x[:4], torch.maximum(x[4:8], y[4:8])))
        labels = torch.cat((target, torch.zeros_like(target[:8])))
        loss = F.binary_cross_entropy_with_logits(
            net(batch), labels, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, bank):
    return torch.cat([net(x).sigmoid() for x in bank.split(128)])[:, 0].numpy()


def power(maps):
    return np.square(maps).sum((1, 2))


class Intrusion:
    def __init__(self, train, valid, seed):
        self.layout = discover(train)
        if self.layout is None:
            raise ValueError("No compatible lattice")
        self.net = learn(self.tiles(train)[0], self.layout[1] / 255, seed)
        self.limit = float(power(fields(self.net, self.tiles(valid)[0])).max())

    def tiles(self, images):
        sites = cells(images, self.layout)[2]
        return crops(images, sites), sites

    def maps(self, image):
        bank, sites = self.tiles(image[None])
        return fields(self.net, bank), sites

    def predict(self, image, shape):
        return strongest(*self.maps(image), self.limit, image.shape[:2], shape)


def strongest(maps, sites, limit, frame, shape):
    strength = power(maps)
    idx = strength.argmax()
    if strength[idx] <= limit:
        return None
    l, t, r, b = sites[idx][1]
    plane = np.zeros(frame, np.float32)
    plane[t:b, l:r] = cv.resize(maps[idx], (r - l, b - t))
    return cv.resize(plane, shape[::-1])


class Consensus:
    """Average soft predictions before selecting a cell and calibrating strength."""

    def __init__(self, models, valid):
        self.models = tuple(models)
        if not self.models:
            raise ValueError("Expected fitted models")
        self.limit = max(float(power(self.maps(im)[0]).max()) for im in valid)

    def maps(self, image):
        bank, sites = self.models[0].tiles(image[None])
        return np.mean([fields(m.net, bank) for m in self.models], axis=0), sites

    def predict(self, image, shape):
        return strongest(*self.maps(image), self.limit, image.shape[:2], shape)


def comparable(route, original, proposed):
    return (
        route == "cells" and original > 0 and original <= 2 * proposed <= 4 * original
    )


def review(model, route, mask, image):
    if route != "cells":
        return mask
    field = model.predict(image, mask.shape)
    if field is not None:
        proposal = field > 0.25
        if comparable(route, int(mask.sum()), int(proposal.sum())):
            return proposal
    return mask


def extend(route, mask, field):
    """Preserve existing evidence and grow only when two estimates agree."""
    if field is None or route != "cells":
        return mask
    proposed = field > 0.25
    n, m = int(mask.sum()), int(proposed.sum())
    if not comparable(route, n, m) or 2 * int((mask & proposed).sum()) < min(n, m):
        return mask
    return mask | proposed
