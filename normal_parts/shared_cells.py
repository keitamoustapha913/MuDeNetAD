"""Estimate additive occupancy from groups of healthy image patches."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .grid_instances import lattice, sections
from .live_grid import shrink


def discover(images):
    mean = np.mean([shrink(x) for x in images], axis=0)
    axes = lattice(mean, 15, 20)
    if axes is None or any(
        a[0] < 5 or a[-1] >= n - 5 for a, n in zip(axes, mean.shape[1::-1])
    ):
        return None
    return axes


def tiles(image, axes):
    im = shrink(image)
    cells = sections(im, axes)[0]
    crops = [
        cv.resize(
            im[t + 2 : b - 2, l + 2 : r - 2], (32, 32), interpolation=cv.INTER_AREA
        )
        for l, t, r, b in cells
    ]
    return np.stack(crops), cells


def inputs(crops, background):
    return torch.from_numpy((crops.astype("f") - background) / 64)


@torch.random.fork_rng(devices=[])
def fit(x, seed, mix=False):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1), nn.Softplus())
    optim = torch.optim.AdamW(net.parameters(), lr=0.01)
    if mix:
        g = torch.Generator().manual_seed(seed)
        x = x.flatten(0, 2)[torch.randperm(x.numel() // 3, generator=g)].reshape_as(x)
    for _ in range(450):
        batch = x[torch.randint(len(x), (24,))]
        mass = net(batch).mean((1, 2))
        empty = net(torch.zeros(1, 3))
        loss = (mass - 1).square().mean() + empty.square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return net.eval()


class Cells:
    def __init__(self, axes, train, valid, seed, mix=False):
        self.axes = axes
        self.background = np.median(train, 0).astype("f")
        x = inputs(train, self.background)
        self.net = fit(x, seed, mix) if seed is not None else None
        mass = self.density(valid).mean((1, 2))
        self.low, self.high = mass.min(), mass.max()

    @torch.no_grad()
    def density(self, crops):
        x = inputs(crops, self.background)
        if self.net is None:
            return x.norm(dim=3).numpy()
        return self.net(x).squeeze(-1).numpy()

    def predict(self, image):
        crops, cells = tiles(image, self.axes)
        values = self.density(crops)
        out = np.zeros(shrink(image).shape[:2], np.uint8)
        for field, (l, t, r, b) in zip(values, cells, strict=True):
            mass = field.mean()
            if mass < self.low:
                out[t + 1 : b - 1, l + 1 : r - 1] = 1
            elif mass > self.high:
                view = cv.resize(field, (r - l - 4, b - t - 4))
                _, mask = cv.threshold(
                    cv.normalize(view, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U),
                    0,
                    1,
                    cv.THRESH_OTSU,
                )
                out[t + 2 : b - 2, l + 2 : r - 2] = mask
        return cv.resize(out, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
