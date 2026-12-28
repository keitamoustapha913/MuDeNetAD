"""Learn irregular splits from healthy crops and check separated marks together."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_neighbor import outline
from .site_scar import channels, fit, probability


def examples(train, region, seed, num=1536):
    rng = np.random.default_rng(seed)
    y, x = np.indices((40, 40)) - 20
    idx = np.argwhere(region)
    data = []
    for i in range(num):
        im = train[i % len(train)]
        v, u = np.clip(idx[rng.integers(len(idx))] - 40, 0, np.array(region.shape) - 80)
        a = cv.resize(
            im[v : v + 80, u : u + 80], (40, 40), interpolation=cv.INTER_AREA
        ).astype("f")

        def noise(n):
            return cv.resize(
                rng.standard_normal((n, n)).astype("f"),
                (40, 40),
                interpolation=cv.INTER_CUBIC,
            )

        t = rng.uniform(0, np.pi)
        dx = x * np.cos(t) + y * np.sin(t) + rng.uniform(-8, 8)
        dy = y * np.cos(t) - x * np.sin(t) + rng.uniform(-8, 8)
        length = rng.uniform(6, 29)
        bend = rng.uniform(-0.02, 0.02) * dx**2
        dy = dy + bend + noise(4) * 1.5 + noise(20) * 0.4
        w = rng.uniform(0.8, 5)
        width = w * (1 - (dx / length) ** 2) + noise(8) * 0.5
        d = width - abs(dy)
        alpha = np.clip(d + 0.7, 0, 1)
        b = a * rng.uniform(0.08, 0.72) + rng.uniform(-10, 15, 3)
        b += noise(12)[:, :, None] * rng.uniform(0, 12)
        rim = np.clip(1 - abs(d + 1) * 0.7, 0, 1) * (dy * rng.choice([-1, 1]) > 0)
        obs = (
            a
            + (b.clip(0, 255) - a) * alpha[:, :, None]
            + rim[:, :, None] * rng.uniform(0, 70)
        )
        if i % 3 == 0:
            obs = a
            alpha *= 0
        data.append(np.vstack([channels(obs.clip(0, 255)), alpha[None].astype("f")]))
    return torch.from_numpy(np.stack(data))


def pair(c, p, r):
    s = c * np.sqrt(p)
    a = cv.dilate(s, np.ones((23, 23), "B"))
    x, y = np.nonzero((s == a) & (s > 0))
    top = np.argsort(s[x, y])[-32:]
    x, y = x[top], y[top]
    d = np.hypot(x[:, None] - x, y[:, None] - y)
    i, j = np.where(np.triu((d > r) & (d < 2 * r)))
    if not len(i):
        return 0, None, 0
    e = np.minimum(s[x[i], y[i]], s[x[j], y[j]])
    k = e.argmax()
    pts = np.array([(x[a], y[a]) for a in (i[k], j[k])])
    l, m = np.linspace(*pts, 16).round().astype(int).T
    return e[k], pts, c[l, m].min()


def mask(p, pts, r, cut):
    out = np.zeros_like(p, bool)
    for y, x in pts:
        local = np.zeros_like(p, "B")
        cv.circle(local, (int(x), int(y)), r // 2, 1, -1)
        _, lab = cv.connectedComponents(np.uint8((p >= p[y, x] * cut) & (local > 0)))
        out |= lab == lab[y, x]
    return out


def fields(im, region, net):
    p = cv.blur(probability(net, im, region), (7, 7))
    c = cv.blur(np.ptp(im, axis=2).astype("f"), (27, 27))
    return c, p


@dataclass
class Split:
    net: object
    region: np.ndarray
    scale: int
    median: float
    limits: np.ndarray
    names = ("split_single", "split_pair", "split_surface")

    @classmethod
    def learn(cls, scar, train, val, seed):
        if scar is None or not len(train) or not len(val):
            return None
        region = scar.region
        if not region.any() or min(region.shape) < 80:
            return None
        scale = 2 * (scar.size + 1)
        median = np.median(np.concatenate([np.ptp(im, axis=2)[region] for im in train]))
        net = fit(examples(train, region, seed), seed)
        limits = np.max(
            [
                (p.max(), pair(c, p, scale)[0])
                for im in val
                for c, p in [fields(im, region, net)]
            ],
            0,
        )
        return cls(net, region, scale, median, limits)

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        return self.review(*fields(im, self.region, self.net), prior)

    def review(self, c, p, prior):
        single = outline(p, prior.shape, 0.1) if p.max() > self.limits[0] else prior
        score, pts, low = pair(c, p, self.scale)
        if pts is None or score <= self.limits[1]:
            return [single, prior, prior]
        both = mask(p, pts, self.scale, 0.1)
        return [single, both, both if low >= self.median else prior]
