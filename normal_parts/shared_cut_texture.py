"""Learn to reject ordinary surface creases after label-independent cut training."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_fissure as cut
from .shared_surface_rank import fit


def ordered(bank):
    """Use group size and then pixels to break ties between interchangeable labels."""
    return sorted(
        bank, key=lambda r: (len(bank[r]), tuple(c.tobytes() for c in bank[r]))
    )


def content(bank):
    return sorted((c for row in bank.values() for c in row), key=lambda c: c.tobytes())


def regions(z):
    n, labels = cv.connectedComponents((cv.blur(z, (3, 3)) > 0).astype("B"))
    for j in range(1, n):
        region = labels == j
        m = cv.resize(region.astype("f"), (80, 80)) > 0.5
        if m.sum() >= 8:
            yield region, m


def texture(c, m):
    b = c.astype("f")
    stats = []
    for d in [1, 2, 4, 8]:
        v = (b - cv.GaussianBlur(b, (0, 0), d))[m]
        intensity = v.mean(1)
        chroma = np.linalg.norm(v - intensity[:, None], axis=1)
        brightness = abs(intensity).mean()
        stats.extend(
            [
                brightness,
                chroma.mean(),
                chroma.mean() / (brightness + 0.01),
                np.percentile(chroma, 90),
            ]
        )
    return stats


def roundness(m):
    small, large = np.linalg.eigvalsh(np.cov(np.where(m)))
    return small / large


def healthy_regions(bank, validation, train, val):
    for role in ordered(bank):
        for crops, fields in [
            (bank[role], train[role]),
            (validation.get(role, []), val.get(role, [])),
        ]:
            for c, z in zip(crops, fields, strict=True):
                for _, m in regions(z):
                    yield c, m


def edited_regions(net, bank, seed, edit):
    rng = np.random.default_rng(seed)
    pairs = [edit(c, c, rng) for role in ordered(bank) for c in bank[role]]
    if not pairs:
        return
    responses = cut.scores(net, [c for c, _ in pairs])
    for (c, target), z in zip(pairs, responses, strict=True):
        for _, m in regions(z):
            if target[m].mean() > 0.25:
                yield c, m


@dataclass
class Gate:
    score: Callable
    limit: float
    compact: float

    @classmethod
    def learn(cls, net, bank, validation, train, val, seed):
        negative = []
        ratios = []
        for c, m in healthy_regions(bank, validation, train, val):
            negative.append(texture(c, m))
            ratios.append(roundness(m))
        if not negative:
            return None
        positive = [
            texture(c, m) for c, m in edited_regions(net, bank, seed + 1000, cut.slit)
        ]
        if not positive:
            return None
        score = fit(negative, positive, seed)
        return cls(score, max(map(score, negative)), float(np.percentile(ratios, 75)))

    def accept(self, c, m):
        textured = self.score(texture(c, m)) > self.limit
        compact = roundness(m) > self.compact
        return {"texture": textured, "compact": compact, "joint": textured or compact}


@dataclass
class Check:
    gate_type = Gate
    methods = ("prior", "sorted", "texture", "compact", "joint")

    base: cut.Fissure
    gate: Gate | None

    @classmethod
    def learn(cls, images, valid, seed):
        regions = cut.surface.select(
            images, cut.surface.Blends.learn(images, valid, seed)
        )
        parts = cut.surface.Portions.learn(regions, images, valid, seed)
        if not parts:
            return None
        bank = cut.collect(images, parts)
        crops = content(bank)
        if not crops:
            return None
        net = cut.surface.train(crops, crops, seed, steps=800, edit=cut.slit)
        return cls.calibrate(parts, net, bank, cut.collect(valid, parts), seed)

    @classmethod
    def calibrate(cls, parts, net, bank, validation, seed):
        train = {r: cut.scores(net, row) for r, row in bank.items()}
        val = {r: cut.scores(net, row) for r, row in validation.items() if r in bank}
        base = cut.Fissure(parts, net, cut.Calibration.learn(train, val))
        return cls(base, cls.gate_type.learn(net, bank, validation, train, val, seed))

    def patches(self, role, c, z, w):
        signal = self.base.calibration.triggers(role, z)["joint"]
        if not signal.any():
            return
        raw = cut.surface.outline(z, signal, w)
        if raw is not None:
            yield "sorted", raw
        if self.gate is None:
            return
        for region, m in regions(z):
            if (signal & region).any():
                patch = cv.resize(region.astype("f"), (w, w)) > 0.5
                for name, accepted in self.gate.accept(c, m).items():
                    if accepted:
                        yield name, patch

    def options(self, image, prior):
        out = dict.fromkeys(self.methods, prior)
        if prior.any():
            return out
        for role, crops in cut.groups(image, self.base.parts):
            if role not in self.base.calibration.mean:
                continue
            for (x, y, w, c), z in zip(
                crops, cut.surface.response(self.base.net, crops), strict=True
            ):
                for key, m in self.patches(role, c, z, w):
                    if out[key] is prior:
                        out[key] = prior.copy()
                    out[key][y : y + w, x : x + w] |= m
        return out


@dataclass
class Inspector:
    base: cut.previous.Inspector
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            cut.previous.Inspector.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
