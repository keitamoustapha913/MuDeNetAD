"""Learn the appearance of depressions and narrow splits on discovered items."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np

from .shared_surface_shading import Inspector as Previous
from .shared_surface_shading import Review, candidates, collect, limits, response, train


def cavity(c, rng, mode="edge"):
    """Darken an uneven depression, optionally illuminating one side of its rim."""
    if mode not in ("edge", "flat"):
        raise ValueError(mode)
    h, w = c.shape[:2]
    a = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(0, h * 0.32)
    yy, xx = np.ogrid[:h, :w]
    x = xx - w / 2 - r * np.cos(a)
    y = yy - h / 2 - r * np.sin(a)
    a = rng.uniform(-np.pi, np.pi)
    u = (x * np.cos(a) + y * np.sin(a)) / rng.uniform(4, 12)
    v = (y * np.cos(a) - x * np.sin(a)) / rng.uniform(3, 8)

    def noise(n):
        return cv.resize(rng.standard_normal((n, n)).astype("f"), (w, h))

    d = (
        np.hypot(u, v)
        + rng.uniform(0.06, 0.23) * noise(25)
        + rng.uniform(0.02, 0.14) * noise(55)
    )
    m = d < 1
    a = rng.uniform(-np.pi, np.pi)
    side = np.clip(u * np.cos(a) + v * np.sin(a), -1, 1)
    base = cv.blur(c.astype("f"), (7, 7))
    shadow = rng.uniform(0.14, 0.66) + rng.uniform(0.05, 0.46) * side
    if mode == "edge":
        rim = np.clip((d - rng.uniform(0.4, 0.85)) * 3, 0, 1) * np.maximum(
            0, side + 0.35
        )
        shadow = shadow + rim * rng.uniform(0.45, 1.3)
    delta = (
        shadow[:, :, None] * base
        + rng.normal(0, 9, 3)
        + noise(55)[:, :, None] * rng.uniform(1, 13)
    )
    alpha = cv.GaussianBlur(m.astype("f"), (5, 5), rng.uniform(0.35, 0.9))[:, :, None]
    return np.clip(c * (1 - alpha) + delta * alpha, 0, 255).astype("B"), m.astype("f")


def slit(c, rng, mode="slit"):
    """Draw a curved, tapering split with a varying cross-section."""
    if mode != "slit":
        raise ValueError(mode)
    h, w = c.shape[:2]
    a = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(0, h * 0.32)
    yy, xx = np.ogrid[:h, :w]
    x = xx - w / 2 - r * np.cos(a)
    y = yy - h / 2 - r * np.sin(a)
    a = rng.uniform(-np.pi, np.pi)
    u = (x * np.cos(a) + y * np.sin(a)) / rng.uniform(10, 31)
    v = y * np.cos(a) - x * np.sin(a)

    def noise(n):
        return cv.resize(rng.standard_normal((n, n)).astype("f"), (w, h))

    bend = rng.uniform(-8, 8) * u * u
    line = cv.remap(
        rng.standard_normal((1, 10)).astype("f"),
        ((u + 1) * 4.5).astype("f"),
        np.zeros((h, w), "f"),
        cv.INTER_CUBIC,
    )
    v = v + bend + rng.uniform(0, 1.3) * line
    rad = rng.uniform(1, 4) * np.sqrt(np.clip(1 - u * u, 0, 1))
    d = np.abs(v) + noise(35) * 0.45
    m = (d < rad) & (abs(u) < 1)
    base = cv.blur(c.astype("f"), (5, 5))
    shadow = rng.uniform(0.25, 0.79) + rng.uniform(-0.45, 0.45) * np.clip(
        v / np.maximum(rad, 1), -1, 1
    )
    delta = (
        shadow[:, :, None] * base
        + rng.normal(0, 7, 3)
        + noise(55)[:, :, None] * rng.uniform(1, 10)
    )
    alpha = cv.GaussianBlur(m.astype("f"), (5, 5), rng.uniform(0.32, 0.93))[:, :, None]
    return np.clip(c * (1 - alpha) + delta * alpha, 0, 255).astype("B"), m.astype("f")


def simulator(mode):
    from .shared_surface_shading import edit

    return {"edge": cavity, "flat": cavity, "slit": slit, "tear": edit, "pit": edit}[
        mode
    ]


class ShapeReview(Review):
    modes = ("unfiltered", "strength", "texture_gate")

    @classmethod
    def fit(cls, parts, images, valid, extra, seed, mode):
        banks = collect(images, parts)
        net = train(
            [im for bank in banks.values() for im in bank],
            seed,
            mode,
            simulate=simulator(mode),
        )
        held = collect(valid, parts)
        other = collect(extra, parts)
        thresholds = {}
        for role, bank in banks.items():
            healthy = bank + held.get(role, []) + other.get(role, [])
            thresholds[role] = limits(healthy, response(net, healthy))
        return cls(parts, net, thresholds)

    def decisions(self, role, image, z):
        limit = self.thresholds[role]
        for mask, v in candidates(image, z):
            yield mask, (True, v[0] > limit[0], v[2] > limit[2])


def extend(z, seeds, margin):
    """Follow weaker connected scores within the healthy group's logit margin."""
    if not seeds.any() or not np.isfinite(margin):
        return seeds
    _, labels = cv.connectedComponents(((z > -margin) | seeds).astype("B"))
    return np.isin(labels, labels[seeds])


class SplitReview(ShapeReview):
    modes = ("single", "paired", "extended", "joint")

    def decisions(self, role, image, z):
        limit = self.thresholds[role]
        accepted = []
        for mask, v in candidates(image, z):
            if v[0] > limit[0]:
                yield mask, (False, False, False, True)
            if v[2] > limit[2]:
                accepted.append(mask)
        if not accepted:
            return
        seeds = np.logical_or.reduce(accepted)
        paired = len(accepted) > 1
        yield seeds, (True, paired, False, False)
        if paired:
            yield extend(z, seeds, limit[0]), (False, False, True, True)


@dataclass
class Inspector:
    base: Previous
    review: SplitReview | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        extra = list(extra)
        base = Previous.learn(sources, images, valid, seed, extra=extra)
        if base.review is None:
            return cls(base, None)
        review = SplitReview.fit(
            base.review.parts,
            images[:96],
            valid,
            chain(images[96:], extra),
            seed,
            "slit",
        )
        return cls(base, review)

    def predict(self, image):
        prior = self.base.predict(image)
        if self.review is None or prior.any():
            return prior
        return self.review.options(image, prior)["joint"]
