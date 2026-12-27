"""Normal-only inventory model for recurring types and paired lengths."""

import numpy as np
import torch

from . import extent_dense, extent_mass, partial_arc, partial_parts, peak_set
from .extent_sets import modes, proposals
from .site_set import allowed


def scores(net, features):
    return net(torch.from_numpy(features)).squeeze(-1).detach().numpy() > 0


class MobileSet:
    @classmethod
    def learn(cls, images, val, pop, seed):
        self = cls()
        self.pop = pop
        k = pop.count
        a, x = map(
            np.stack, zip(*(peak_set.observe(im, pop) for im in images), strict=True)
        )
        y = np.stack([peak_set.observe(im, pop)[1] for im in val])
        self.types, self.expected, rate = peak_set.analyze(x[:, :k], y[:, :k], seed)
        shuffled = peak_set.analyze(x[:, :k], y[:, :k], seed, True)[2]
        if not allowed(self.expected, k, rate, shuffled):
            return None
        self.present = peak_set.presence(x, k, seed)
        if np.mean(scores(self.present, y).sum(1) == k) < 0.95:
            return None
        sizes = modes([proposals(im) for im in images[::8]])
        if len(sizes) != 2:
            return None
        examples = [
            (im, p)
            for im in images
            if (p := extent_dense.teachers(im, sizes)) is not None
        ]
        if len(examples) < 2:
            return None
        train, pairs = zip(*examples, strict=True)
        print("Lengths", sizes, "examples", len(train), flush=True)
        self.dense = extent_dense.train(train, np.stack(pairs), seed)
        records = [extent_dense.observe(im, self.dense) for im in val]
        self.limits = extent_dense.calibrate(records)
        self.weak = min(r[0][1] for r in records)
        self.material = [
            extent_mass.material(train, np.stack(pairs), s)
            for s in (seed, {42: 13, 7: 31}.get(seed, seed + 1))
        ]
        self.low = min(self.amount(im) for im in val)
        self.region = extent_mass.bounds(images)
        self.radius = r = 2 * pop.radius
        points = (a[:, :k, 1:] + 0.5) * 4 / r - 0.5
        labels = scores(self.types, x[:, :k]).astype(int)
        self.fragment = partial_parts.fit(
            [partial_parts.resize(im, r) for im in images], points, labels, seed, False
        )
        valid = [self.locate(im) for im in val]
        self.spare = max(row[-1, 0] for row in valid)
        bank = np.stack(
            [
                partial_arc.polar(im, row[:k, 1:], r)
                for im, row in zip(images, a, strict=True)
            ]
        )
        self.arc = partial_arc.fit(bank, seed)
        self.limit = max(
            self.damage(im, row)[0] for im, row in zip(val, valid, strict=True)
        )
        return self

    def locate(self, im):
        return partial_parts.locate(
            self.fragment, partial_parts.resize(im, self.radius), self.pop.count
        )

    def damage(self, im, row):
        centers = (row[:-1, 2:] + 0.5) * self.radius / 4 - 0.5
        signals = partial_arc.score(
            self.arc, partial_arc.polar(im, centers, self.radius)
        )
        severity = signals.mean(1)
        i = severity.argmax()
        return severity[i], partial_arc.masks(
            im.shape[:2], centers[i], self.radius, signals[i]
        )[0]

    def amount(self, im):
        return np.mean([extent_mass.mass(m, im) for m in self.material])

    def inspect(self, im):
        peaks, features = peak_set.observe(im, self.pop)
        active = scores(self.present, features)
        types = scores(self.types, features)
        mask = peak_set.outline(
            self.pop, self.region, peaks, active, types, self.expected, True
        )
        record = extent_dense.observe(im, self.dense)
        missing = record[0][1] < self.weak and self.amount(im) < self.low
        base = (
            mask
            if mask.any()
            else extent_dense.outline(im.shape[:2], record, self.limits, self.dense[-1])
        )
        if missing:
            return self.region, self.region
        if mask.any():
            row = self.locate(im)
            if partial_parts.complete(row, self.expected, self.spare):
                severity, disk = self.damage(im, row)
                return base, disk if severity > self.limit else np.zeros_like(mask)
        return base, base
