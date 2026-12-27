"""Recognize repeated damage using a first detected spot as a local reference."""

import numpy as np
import torch
from torch import nn

from .local_hollow import RINGS, minima
from .spot_context import synthesize


def sample(im, pt):
    y, x = (pt + RINGS).transpose(2, 0, 1)
    return im[y.clip(0, len(im) - 1), x.clip(0, im.shape[1] - 1)]


def describe(samples):
    u = samples.astype("f")
    means = u.mean(2)
    inner = means[:, 0]
    outer = means[:, 3:].mean(1)
    return np.concatenate([inner / 128, outer / 128, (outer - inner) / 32], 1)


def pairs(images, seed, n):
    rng = np.random.default_rng(seed)
    locations = rng.integers(
        [len(images), images.shape[1] - 40, images.shape[2] - 40], size=(n, 3)
    )
    crops = np.stack([images[i, y : y + 41, x : x + 41] for i, y, x in locations])
    angle = rng.uniform(-np.pi, np.pi, n)
    radius = rng.uniform(12, 40, n)
    locations[:, 1:] += np.rint(
        radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    ).astype(int)
    locations[:, 1:] = locations[:, 1:].clip(0, np.array(images.shape[1:3]) - 41)
    other = np.stack([images[i, y : y + 41, x : x + 41] for i, y, x in locations])
    # Matching seeds reproduce the same damage parameters on different backgrounds.
    a = synthesize(crops, seed)
    b = synthesize(other, seed)
    reference = []
    query = []
    labels = []
    for orig, first, second in zip(other, a, b, strict=True):
        pts = minima(first)
        if not len(pts):
            continue
        point = pts[np.linalg.norm(pts - 20, axis=1).argmin()]
        if np.linalg.norm(point - 20) > 6:
            continue
        anchor = sample(first, point)
        for im, label in [(orig, 0), (second, 1)]:
            candidates = minima(im)
            if not len(candidates):
                continue
            p = candidates[np.linalg.norm(candidates - 20, axis=1).argmin()]
            if np.linalg.norm(p - 20) > (6 if label else 18):
                continue
            reference.append(anchor)
            query.append(sample(im, p))
            labels.append(label)
    if not labels:
        return np.empty((0, 9), "f"), np.empty((0, 9), "f"), np.empty(0, "f")
    return (
        describe(np.stack(reference)),
        describe(np.stack(query)),
        np.array(labels, dtype="f"),
    )


def match(a, b, mode):
    if mode == "solo":
        return b
    return np.concatenate([a, b, np.abs(a - b)], axis=1)


def fit(data, seed, mode):
    a, b, y = data
    x = torch.from_numpy(match(a, b, mode))
    t = torch.from_numpy(y)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(500):
            idx = torch.randint(len(t), (256,))
            z = net(x[idx]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(z, t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def score(net, a, b, mode):
    return net(torch.from_numpy(match(a, b, mode))).numpy().ravel()


def nearby(im, pt):
    points = minima(im)
    d = np.linalg.norm(points - pt, axis=1)
    return points[(d > 0) & (d <= 2 * RINGS.max())]


def rank(im, pt, net, mode):
    points = nearby(im, pt)
    if not len(points):
        return []
    samples = describe(np.stack([sample(im, q) for q in [pt, *points]]))
    return list(
        zip(
            points,
            score(net, np.repeat(samples[:1], len(points), axis=0), samples[1:], mode),
            strict=True,
        )
    )


def expand(im, pt, outline, net, mode):
    from .hollow_extent import extent

    mask = extent(outline, im, pt)
    for candidate, z in rank(im, pt, net, mode):
        if z > 0:
            mask |= extent(outline, im, candidate)
    return mask


def diagnostic(net, data, mode):
    a, b, y = data
    hits = score(net, a, b, mode) > 0
    return [
        int(hits[y == 1].sum()),
        int(y.sum()),
        int(hits[y == 0].sum()),
        int((1 - y).sum()),
    ]


class CompanionCheck:
    def __init__(self, train, val, seeds):
        from .hollow_extent import ExtentCheck

        self.previous = ExtentCheck(train, val, seeds)
        self.nets = {}
        self.limits = {"cutoffs": self.previous.limits, "controls": {}}
        valid = pairs(val, 173, 1400)
        for s in (42, 7):
            data = pairs(train, s, 5500)
            for mode in ("solo", "paired"):
                net = fit(data, s, mode)
                self.nets[mode, s] = net
                self.limits["controls"][mode + str(s)] = diagnostic(net, valid, mode)

    def masks(self, im):
        from .hollow_extent import extent

        pt = self.previous.detector.proposals(im).get("full")
        if pt is None:
            return {}
        result = {}
        for s, outline in self.previous.nets.items():
            result["single" + str(s)] = extent(outline, im, pt)
            for mode in ("solo", "paired"):
                result[mode + str(s)] = expand(
                    im, pt, outline, self.nets[mode, s], mode
                )
        return result


class CompanionInspector:
    def __init__(self, base, relation):
        self.base = base
        self.relation = relation

    @property
    def route(self):
        return self.base.route

    @classmethod
    def learn(cls, train, val, seed):
        from .hollow_extent import HollowInspector

        base = HollowInspector.learn(train, val, seed)
        if base.net is None or not base.detector.models:
            return cls(base, None)
        data = pairs(train, seed, 5500)
        if len(np.unique(data[2])) < 2:
            return cls(base, None)
        return cls(base, fit(data, seed, "paired"))

    def predict(self, im):
        if self.relation is None:
            return self.base.predict(im)
        old = self.base.prior.predict(im)
        if old.any():
            return old
        pt = self.base.detector.proposals(im).get("full")
        if pt is None:
            return old
        return expand(im, pt, self.base.net, self.relation, "paired")
