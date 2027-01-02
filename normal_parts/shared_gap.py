"""Measure unexpected texture in the gaps between discovered items."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_loose_patch as previous
from .shared_blends import Blends, select
from .shared_portions import Portions

SCALES = (1, 2, 4)


def bright(channel):
    return channel > cv.threshold(channel, 0, 255, cv.THRESH_OTSU)[0]


def fields(image, zone):
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    s = cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1]
    gap = zone & bright(g) & (s < cv.threshold(s, 0, 255, cv.THRESH_OTSU)[0])
    distance = cv.distanceTransform(gap.astype("B"), cv.DIST_L2, 5)
    g = g.astype("f")
    values = []
    for scale in SCALES:
        deviation = abs(g - cv.GaussianBlur(g, (0, 0), scale))
        # Stay clear of ordinary edges at the scale being measured.
        values.append(cv.blur(deviation, (11, 11)) * (distance > 2 * scale + 5))
    return np.stack(values), gap, distance.max()


def expand(seeds, gap, radius):
    return gap & (cv.distanceTransform((~seeds).astype("B"), cv.DIST_L2, 5) <= radius)


def outlines(excess, gap, radius):
    seeds = excess.any(0)
    blank = np.zeros_like(gap)
    if not seeds.any():
        return dict.fromkeys(("any_scale", "agreement", "fixed", "joint"), blank)
    fixed = expand(seeds, gap, radius / 2)
    if not excess.all(0).any():
        return {"any_scale": fixed, "agreement": blank, "fixed": blank, "joint": blank}
    # Spread of the warning pixels estimates the extent of the disruption.
    spread = np.sqrt(sum(axis.var() for axis in np.where(seeds)))
    return {
        "any_scale": fixed,
        "agreement": seeds,
        "fixed": fixed,
        "joint": expand(seeds, gap, min(radius, spread)),
    }


@dataclass
class Reference:
    zone: np.ndarray
    limits: np.ndarray
    radius: float

    @classmethod
    def fit(cls, zone, images, valid):
        sizes = []
        limits = np.zeros(len(SCALES), dtype="f")
        for im in [*images, *valid]:
            signals, _, size = fields(im, zone)
            sizes.append(size)
            np.maximum(limits, signals.max((1, 2)), out=limits)
        if limits.min() <= 0:
            return None
        return cls(zone, limits, float(np.median(sizes[: len(images)])))


@dataclass
class Gaps:
    refs: list[Reference]

    @classmethod
    def learn(cls, images, valid, seed):
        if not len(images) or not len(valid):
            return None
        model = select(images, Blends.learn(images, valid, seed))
        refs = []
        for part in Portions.learn(model, images, valid, seed):
            zone = (
                cv.resize(
                    part.zone.astype("B"),
                    images[0].shape[1::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            ref = Reference.fit(zone, images, valid)
            if ref is not None:
                refs.append(ref)
        return cls(refs) if refs else None

    def options(self, image, prior):
        result = dict.fromkeys(
            ("prior", "any_scale", "agreement", "fixed", "joint"), prior
        )
        if prior.any():
            return result
        for ref in self.refs:
            signals, gap, _ = fields(image, ref.zone)
            for name, mask in outlines(
                signals > ref.limits[:, None, None], gap, ref.radius
            ).items():
                result[name] = result[name] | mask
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    gaps: Gaps | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Gaps.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.gaps is None else self.gaps.options(image, prior)["joint"]
