"""Learn a stable mix of landmark appearances from healthy groups."""

from dataclasses import dataclass

import numpy as np
import torch

from .peak_set import analyze
from .site_crowd import Crowd, interiorvec, locate
from .site_orbit import vacancy


@torch.no_grad()
def deviation(net, x, expected):
    votes = net(torch.from_numpy(x)).squeeze(-1).sigmoid()
    return (votes.sum(-1) - expected).abs().numpy()


@dataclass
class Assortment:
    names = ("validation_mix", "healthy_mix", "layout_mix")
    crowd: Crowd
    layouts: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    net: object
    expected: int
    validation: float
    healthy: float

    @classmethod
    def learn(cls, regions, train, val, seed):
        if regions is None or regions.box is None:
            return None
        with torch.random.fork_rng(devices=[]):
            c = Crowd.learn(train, val, seed)
            if c is None:
                return None
            return cls.fit(
                c, train, val, locate(c.detector, train), locate(c.detector, val), seed
            )

    @classmethod
    def fit(cls, c, train, val, t, v, seed):
        def features(ims, points):
            return np.stack(
                [
                    interiorvec(im, p[:-1], c.radius)
                    for im, p in zip(ims, points, strict=True)
                ]
            ).astype("f")

        a, b = features(train, t), features(val, v)
        center, scale = a.mean((0, 1)), a.std((0, 1)).clip(0.01)
        a, b = (a - center) / scale, (b - center) / scale
        net, expected, score = analyze(a, b, seed)
        if (
            not 0 < expected < a.shape[1]
            or score < 0.95
            or score <= analyze(a, b, seed, True)[2]
        ):
            return None
        limit = float(deviation(net, b, expected).max())
        healthy = max(limit, float(deviation(net, a, expected).max()))
        return cls(c, t[:, :-1, 1::-1], center, scale, net, expected, limit, healthy)

    def options(self, im, prior):
        return self.review(im, prior, np.column_stack(self.crowd.detector.locate(im)))

    def review(self, im, prior, points):
        c = self.crowd
        active = points[points[:, 2] > c.limit]
        k = self.layouts.shape[1]
        unchanged = [prior] * len(self.names)
        x, y = active[:, :2].astype(int).T
        if not len(active) or len(active) > k or not c.part[y, x].all():
            return unchanged
        if len(active) < k:
            if (prior & c.part).sum() > 0.9 * c.part.sum():
                gap = vacancy(c.part, active[:, 1::-1], self.layouts, c.radius)
                if gap.any():
                    unchanged[-1] = (prior & ~c.part) | gap
            return unchanged
        if prior.sum() >= c.part.sum() or (prior & c.part).any():
            return unchanged
        f = interiorvec(im, active, c.radius).astype("f")
        error = deviation(self.net, (f - self.center) / self.scale, self.expected)
        return [
            prior | c.part if error > limit else prior
            for limit in (self.validation, self.healthy, self.healthy)
        ]
