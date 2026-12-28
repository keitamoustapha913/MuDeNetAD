"""Recheck joint inventory alerts against learned types and normal profiles."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .peak_set import analyze
from .site_ring_scale import holefeatures, sample


def describe(views):
    return (holefeatures(views[..., :32, :]) / 64).reshape(*views.shape[:-2], -1)


def signatures(views):
    variation = np.stack(
        [
            views[..., a:b, :].mean(-2).std(-1) / 25
            for a, b in [(0, 9), (10, 15), (15, 21), (23, 30)]
        ],
        -1,
    )
    return torch.from_numpy(np.concatenate([describe(views), variation], -1))


def distances(bank, views):
    return (
        torch.cdist(signatures(views).flatten(0, -2), bank)
        .amin(-1)
        .numpy()
        .reshape(views.shape[:-2])
    )


def band(rows):
    profile = np.median(rows[:, :32], axis=(0, 2))
    base = profile[:5].mean()
    hits = np.flatnonzero(profile > base + 0.5 * (profile.max() - base))
    if len(hits) < 2:
        return None
    return int(hits[0]), int(hits[-1]) + 1


@dataclass
class Surplus:
    names = ("surplus_type", "surplus_review")
    pop: object
    net: object
    expected: int
    bank: torch.Tensor
    limit: float
    brightness: float
    bounds: list

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        pop = area.inv.pop
        sets = [
            np.stack([sample(im, pop, False)[1][: pop.count] for im in images])
            for images in (train[::4], val)
        ]
        return cls.fit(pop, *sets, seed)

    @classmethod
    @torch.no_grad()
    def fit(cls, pop, train, val, seed):
        x = describe(train)
        with torch.enable_grad():
            net, expected, agree = analyze(x, describe(val), seed)
        if agree < 0.95 or not 0 < expected < pop.count:
            return None
        group = net(torch.from_numpy(x)).squeeze(-1).numpy() > 0
        bounds = [band(train[group == q]) for q in (False, True)]
        if None in bounds:
            return None
        bank = signatures(train).flatten(0, 1)
        return cls(
            pop,
            net,
            expected,
            bank,
            distances(bank, val).max(),
            val[:, :, :8].mean((2, 3)).max(),
            bounds,
        )

    @torch.no_grad()
    def review(self, prior, peaks, views):
        n = self.pop.count + 1
        centers = np.rint(peaks[:n, 1:]).astype(int)
        if not prior[centers[:, 1], centers[:, 0]].all():
            return [prior, prior]
        r = self.pop.radius
        disks = np.zeros_like(prior, dtype="B")
        for point in centers:
            cv.circle(disks, tuple(point), 2 * r, 1, -1)
        if (prior & ~disks.astype(bool)).sum() > disks.sum() or (
            prior & disks.astype(bool)
        ).sum() != disks.sum():
            return [prior, prior]
        rows = views[:n]
        groups = self.net(torch.from_numpy(describe(rows))).squeeze(-1).numpy() > 0
        extra = groups if groups.sum() > self.expected else ~groups
        atypical = distances(self.bank, rows) > self.limit
        rest = prior & (disks == 0)
        if atypical.any():
            mask = rest.astype("B")
            # Keep components that connect to an independent warning.
            if rest.any():
                near = cv.dilate(mask, np.ones((3, 3), "B"))
                for point in centers:
                    disk = cv.circle(np.zeros_like(mask), tuple(point), 2 * r, 1, -1)
                    if (near & disk).sum() > r:
                        mask |= disk
            for i in np.flatnonzero(atypical):
                if rows[i, :8].mean() <= self.brightness:
                    cv.circle(mask, tuple(centers[i]), 2 * r, 1, -1)
            return [prior, mask.astype(bool)]
        mask = rest.astype("B")
        for i in np.flatnonzero(extra):
            inner, outer = self.bounds[int(groups[i])]
            cv.circle(mask, tuple(centers[i]), round(outer * r / 10), 1, -1)
            cv.circle(mask, tuple(centers[i]), round(inner * r / 10), 0, -1)
        return [mask.astype(bool)] * 2

    def options(self, im, prior):
        if prior.sum() < np.pi * (2 * self.pop.radius) ** 2 * self.pop.count:
            return [prior, prior]
        return self.review(prior, *sample(im, self.pop, False))
