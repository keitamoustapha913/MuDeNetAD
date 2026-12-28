"""Learn to recognize the exterior through openings in a recurring enclosure."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_enclosure as be


def features(im):
    x = cv.blur(im, (3, 3)).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return np.dstack(
        (x, cv.blur(g, (7, 7)), cv.blur(abs(g - cv.blur(g, (3, 3))), (5, 5)))
    )


def depthmap(im):
    f = be.frame(im)
    if f is None:
        return
    outer = be.enclosure(im.shape[:2], f, np.zeros((2, 2)))
    if outer is None or outer.all():
        return None
    return cv.distanceTransform(outer.astype("B"), cv.DIST_L2, 3)


def learn_background(train, seed, radius):
    rng = np.random.default_rng(seed)
    samples = []
    for im in train[::4]:
        d = depthmap(im)
        if d is None or d.max() <= 2 * radius:
            continue
        x = features(im)
        samples.append([rng.choice(x[m], 512) for m in (d > 2 * radius, d == 0)])
    if not samples:
        return None
    x = np.concatenate(samples, axis=1).reshape(-1, 5)
    y = torch.arange(2).repeat_interleave(len(x) // 2).float()
    mu, sd = x.mean(0), x.std(0).clip(1)
    z = torch.tensor((x - mu) / sd)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(500):
            i = torch.randint(len(y), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(net(z[i])[:, 0], y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, mu, sd


@torch.no_grad()
def signal(im, model):
    net, mu, sd = model
    d = depthmap(im)
    if d is None:
        return None
    x = features(im)
    return net(torch.from_numpy((x - mu) / sd)).numpy()[:, :, 0], d


def candidates(s, d, radius):
    # Estimate the outline across small gaps. Pad before closing to avoid
    # treating the edge of the photograph as part of the enclosure.
    high = max(0, np.percentile(s[d == 0], 5))
    inside = cv.morphologyEx(np.uint8(s <= 0), cv.MORPH_OPEN, np.ones((5, 5), "B"))
    span = 12 * radius
    pad = span + 5
    expanded = cv.distanceTransform(1 - np.pad(inside, pad), cv.DIST_L2, 5) <= span
    dep = (
        cv.distanceTransform(expanded.astype("B"), cv.DIST_L2, 5)[pad:-pad, pad:-pad]
        - span
    )
    core = (s > high) & (dep > radius)
    n, labels, st, _ = cv.connectedComponentsWithStats(
        np.uint8((s > 0) & (dep > radius * 0.3))
    )
    weights = np.bincount(labels[core], minlength=n)
    weights[0] = 0
    return np.where(weights > st[:, 4] * 0.25, weights, 0), labels


@dataclass
class Exterior:
    names = ("exterior",)
    model: tuple
    radius: int
    limit: float

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(val):
            return None
        radius = area.inv.pop.radius
        model = learn_background(train, seed, radius)
        if model is None:
            return None
        limit = radius**2
        for im in val:
            pair = signal(im, model)
            if pair is None:
                return None
            limit = max(limit, candidates(*pair, radius)[0].max())
        return cls(model, radius, limit)

    def options(self, im, prior):
        pair = signal(im, self.model)
        if pair is None:
            return [prior]
        weights, labels = candidates(*pair, self.radius)
        if weights.max() <= self.limit:
            return [prior]
        mask = weights[labels] > self.limit
        return [prior | mask]
