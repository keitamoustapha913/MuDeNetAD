"""Learn the extent of recurring foreground appearance from normal images."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def pixels(im):
    x = cv.resize(im, (96, 96), interpolation=cv.INTER_AREA).astype("f") / 127.5 - 1
    return torch.from_numpy(x)


def fit(images, seed):
    # Randomly sampled colors predict whether they were seen near the frame.
    x = torch.stack([pixels(im) for im in images])
    axis = torch.linspace(-1, 1, x.shape[1])
    border = torch.maximum(axis.abs()[:, None], axis.abs()[None, :]) > 0.9
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        optim = torch.optim.AdamW(net.parameters(), lr=0.01)
        groups = [x[:, m].reshape(-1, 3) for m in (border, ~border)]
        target = torch.arange(2, dtype=torch.float32).repeat_interleave(512)
        for _ in range(500):
            batch = torch.cat([g[torch.randint(len(g), (512,))] for g in groups])
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch).flatten(), target
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
    return net.eval()


@torch.no_grad()
def spread(net, im):
    weight = (net(pixels(im)).squeeze(-1).sigmoid().numpy() - 0.9).clip(0)
    widths = []
    for axis in (0, 1):
        mass = weight.sum(axis)
        if mass.sum() == 0:
            widths.append(0.0)
        else:
            cdf = np.cumsum(mass) / mass.sum()
            a, b = np.searchsorted(cdf, [0.05, 0.95])
            widths.append(float(b - a))
    return widths + [float(weight.sum())]


class Spread:
    def __init__(self, train, val, seed):
        self.net = fit(train, seed)
        normal = np.array([spread(self.net, im) for im in list(train) + list(val)])
        self.low = normal.min(0)
        self.mid = np.median(normal, axis=0)

    def ratios(self, im):
        values = spread(self.net, im)
        return np.divide(values, self.low, out=np.ones(3), where=self.low > 0)


def collapsed(ratios, mode="selective"):
    x, y, mass = ratios
    if mode == "mass":
        return mass < 0.1
    if mode == "extent":
        return min(x, y) < 0.75
    if mode != "selective":
        raise ValueError(mode)
    # When some material disappears, leave localization to the existing model.
    return mass < 0.1 or (min(x, y) < 0.75 and mass >= 0.75)


class SpreadInspector:
    def __init__(self, prior, train, val, seed):
        self.prior = prior
        self.model = Spread(train, val, seed)

    def predict(self, im):
        if collapsed(self.model.ratios(im)):
            return np.ones(im.shape[:2], bool)
        return self.prior.predict(im)
