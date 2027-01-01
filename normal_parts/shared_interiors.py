"""Measure local appearance support within automatically discovered regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from . import shared_portions as portions


def features(im):
    a = cv.resize(im, (160, 128), interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    v = [a / 32]
    for s in [1, 3, 7]:
        d = np.abs(g - cv.GaussianBlur(g, (0, 0), s))
        v.append(np.log1p(cv.resize(d, (160, 128), interpolation=cv.INTER_AREA)))
    return cv.blur(np.dstack(v), (3, 3))


def territories(ms):
    # assign outer band to nearest
    d = np.stack([cv.distanceTransform((~m).astype("B"), 2, 5) for m in ms])
    ids = d.argmin(0)
    return [(ids == i) & (d[i] < 5) for i in range(len(ms))]


def components(z, core, hi=1.05):
    seeds = (z > hi) & core
    if not seeds.any():
        return np.zeros_like(z, bool)
    _, cc = cv.connectedComponents((z > 0.5).astype("B"))
    return np.isin(cc, np.unique(cc[seeds]))


def residual(part, field):
    items = portions.peaks(field, part.region)
    if len(items) != part.count:
        return np.zeros_like(part.zone)
    left = part.zone.astype("B")
    for _, y, x in items:
        cv.circle(left, (int(x), int(y)), round(part.radius * 1.1), 0, -1)
    gap = (field > 0) & (left > 0)
    d = cv.distanceTransform(gap.astype("B"), cv.DIST_L2, 5)
    threshold = round(part.radius * 0.4)
    if d.max() <= threshold:
        return np.zeros_like(part.zone)
    _, cc = cv.connectedComponents(gap.astype("B"))
    m = np.isin(cc, np.unique(cc[d > threshold]))
    k = 2 * round(part.radius / 6) + 1
    cleaned = cv.morphologyEx(m.astype("B"), cv.MORPH_OPEN, np.ones((k, k), "B"))
    return cv.dilate(cleaned, np.ones((max(1, k - 2),) * 2, "B")) > 0


def score(x, areas, trees):
    out = np.zeros(x.shape[:2], "f")
    for m, tree in zip(areas, trees, strict=True):
        out[m] = tree.query(x[m], eps=0.3)[0]
    return cv.blur(out, (5, 5))


@dataclass
class Interiors:
    masks: list
    parts: list
    areas: list
    trees: list
    scale: np.ndarray
    limits: list
    widths: list

    @classmethod
    def learn(cls, model, parts, images, valid, sample_seed=42):
        if model is None:
            return None
        x = np.stack([features(im) for im in images])
        areas = territories(model.masks)
        trees = []
        for m in areas:
            a = x[:, m].reshape(-1, x.shape[-1])
            if not len(a):
                return None
            trees.append(
                cKDTree(a[np.random.default_rng(sample_seed).choice(len(a), 24000)])
            )
        checks = np.stack([score(features(im), areas, trees) for im in valid])
        scale = np.ones(x.shape[1:3], "f")
        for m in areas:
            scale[m] = max(checks[:, m].max(), 1e-5)
        normalized = checks / scale
        limits = [normalized[:, m].mean(1).max() for m in model.masks]
        widths = [x[:, m].std(1).mean() for m in model.masks]
        return cls(model.masks, parts, areas, trees, scale, limits, widths)

    def options(self, image, prior):
        z = score(features(image), self.areas, self.trees) / self.scale
        coarse = (
            cv.resize(prior.astype("B"), z.shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )

        def up(mask):
            return (
                cv.resize(
                    mask.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )

        core = np.any(self.masks, 0)
        small = components(z, core)
        local = up(small)
        result = {
            "prior": prior,
            "border": prior | up(components(z, np.ones_like(core))),
            "core": prior | local,
        }
        refined = prior.copy()
        for m, width, limit in zip(self.masks, self.widths, self.limits, strict=True):
            if (
                width < 0.5
                and coarse[m].mean() > 0.3
                and coarse.sum() < 1.7 * m.sum()
                and z[m].mean() <= limit
            ):
                refined[:] = False
        field = portions.field(image) if self.parts else None
        vacancy = any((field[part.zone] > 0).mean() < part.low for part in self.parts)
        size = small.sum()
        # A long narrow response may trace an interface within a larger change.
        # Only a compact response can replace a broad, non-vacancy warning.
        radius = cv.distanceTransform(small.astype("B"), cv.DIST_L2, 5).max()

        if (
            size
            and not vacancy
            and np.pi * radius**2 > 0.5 * size
            and size < 0.4 * min(m.sum() for m in self.masks)
            and coarse.sum() < 1.5 * max(m.sum() for m in self.masks)
            and (coarse & small).sum() > 0.5 * size
            and coarse.sum() > 3 * size
        ):
            refined = local.copy()
        result["refine"] = refined | local
        gap = np.zeros_like(core)
        if field is not None:
            for part in self.parts:
                patch = residual(part, field)
                if patch.any() and coarse[part.zone].mean() > 0.5:
                    refined[:] = False
                gap |= patch
        result["complete"] = refined | local | up(gap)
        return result


@dataclass
class Inspector:
    base: portions.Inspector
    interior: Interiors | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = portions.Inspector.learn(sources, images, valid, seed)
        return cls(
            base, Interiors.learn(base.base.base.blends, base.parts, images, valid)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.interior is None
            else self.interior.options(image, prior)["complete"]
        )
