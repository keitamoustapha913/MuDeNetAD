"""Estimate texture coverage outside a discovered inventory of compact parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(im, points, area, k):
    """Remove detected patches before measuring local contrast at four scales."""
    h, w = im.shape[:2]
    sy, sx = h / 96, w / 128
    mask = cv.resize(area, (w, h), interpolation=cv.INTER_NEAREST)
    for y, x in points:
        cv.circle(
            mask,
            (round((x + 0.5) * sx), round((y + 0.5) * sy)),
            round(k * (sx + sy) / 4),
            0,
            -1,
        )
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    r = cv.resize(
        np.abs(g - cv.blur(g, (7, 7))) * mask, (160, 110), interpolation=cv.INTER_AREA
    )
    return (
        torch.from_numpy(
            np.stack([cv.blur(r, (size, size)) for size in (1, 3, 7, 13)], -1)
        )
        / 10
    )


@torch.random.fork_rng(devices=[])
def train(x, seed, steps=250):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    x = x.flatten(1, 2)
    idx = x[:, :, 2].topk(min(2000, x.shape[1])).indices
    sample = x[torch.arange(len(x))[:, None], idx]
    threshold = sample[:, :, 2].mean()
    for _ in range(steps):
        a = sample[torch.randint(len(x), (16,))]
        p = net(a)[:, :, 0]
        y = (a[:, :, 2] > threshold).float()
        mass = p.mean(1)
        loss = (
            F.binary_cross_entropy(p, y) + 100 * mass.var() + 0.3 * (p * (1 - p)).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), float(threshold)


def dominance(field):
    _, _, stats, _ = cv.connectedComponentsWithStats((field > 0.5).astype("B"))
    sizes = stats[1:, cv.CC_STAT_AREA]
    return float(sizes.max() / sizes.sum()) if len(sizes) else 0.0


def limits(mass, n):
    minimum = float(mass.min())
    return minimum, minimum - float(mass[:n].std())


@dataclass
class Residual:
    net: nn.Module
    threshold: float
    bounds: dict
    area: np.ndarray
    k: int

    @classmethod
    @torch.no_grad()
    def calibrate(cls, net, threshold, x, n, area, k):
        model = cls(net, threshold, {}, area, k)
        for key in ("direct", "neural"):
            mass = np.array([model.fields(im)[key].mean() for im in x])
            model.bounds[key] = limits(mass, n)
        return model

    @classmethod
    def learn(cls, images, centers, area, k, n, seed):
        x = torch.stack(
            [features(im, c, area, k) for im, c in zip(images, centers, strict=True)]
        )
        net, threshold = train(x[:n], seed)
        return cls.calibrate(net, threshold, x, n, area, k)

    @torch.no_grad()
    def fields(self, x):
        return {
            "direct": (x[:, :, 2] > self.threshold).float().numpy(),
            "neural": self.net(x)[:, :, 0].numpy(),
        }

    def options(self, im, points, prior):
        result = dict.fromkeys(
            ("prior", "direct", "minimum", "buffered", "complete"), prior
        )
        if prior.any():
            return result
        maps = self.fields(features(im, points, self.area, self.k))
        area = cv.resize(self.area, im.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
        for key, z in maps.items():
            raw, limit = self.bounds[key]
            if key == "neural":
                if z.mean() < raw:
                    result["minimum"] = area
                if z.mean() < limit:
                    result["buffered"] = area
            if z.mean() < limit and dominance(z) > 2 / 3:
                result["complete" if key == "neural" else "direct"] = area
        return result
