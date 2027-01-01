"""Discover stable inventories of separate items within learned material regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_grain as grain
from . import shared_roles as roles


def field(im):
    a = cv.resize(im, (160, 128), interpolation=cv.INTER_AREA)
    s = cv.cvtColor(a, cv.COLOR_BGR2HSV)[:, :, 1]
    return cv.distanceTransform(
        cv.morphologyEx(
            (s > cv.threshold(s, 0, 255, cv.THRESH_OTSU)[0]).astype("B"),
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)),
        ),
        cv.DIST_L2,
        5,
    )


def maxima(f, m):
    g = cv.GaussianBlur(f, (0, 0), 1.2)
    a = cv.dilate(g, np.ones((13, 13), "B"))
    y, x = np.where((g == a) & m & (g > 0))
    return sorted(zip(g[y, x], y, x), reverse=True)


def peaks(f, m):
    out = []
    for p, y, x in maxima(f, m):
        if p > 3 and all(
            (y - yy) ** 2 + (x - xx) ** 2 > (1.25 * r) ** 2 for r, yy, xx in out
        ):
            out.append((p, y, x))
    return out


def descriptors(im, p, scale=1.25):
    a = []
    sy, sx = np.array(im.shape[:2]) / [128, 160]
    for r, y, x in p:
        b = cv.getRectSubPix(
            im,
            (max(1, int(r * scale * sx)), max(1, int(r * scale * sy))),
            (float((x + 0.5) * sx - 0.5), float((y + 0.5) * sy - 0.5)),
        ).astype("f")
        g = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
        d = np.abs(g - cv.GaussianBlur(g, (0, 0), 2))
        h = cv.cvtColor(b / 255, cv.COLOR_BGR2HSV)
        hue = (h[:, :, 0] + 180) % 360 - 180
        v = np.dstack(
            [b, b[:, :, 1] - b[:, :, 0], b[:, :, 2] - b[:, :, 1], hue, h[:, :, 1], d]
        )
        a.append(
            np.r_[
                v.mean((0, 1)),
                v.std((0, 1)),
                np.percentile(v, [10, 50, 90], axis=(0, 1)).flatten(),
            ]
        )
    return np.stack(a)


def footprint(sets, shape):
    zone = np.zeros(shape, "B")
    for items in sets:
        for r, y, x in items:
            cv.circle(zone, (int(x), int(y)), round(float(r)), 1, -1)
    cv.fillConvexPoly(zone, cv.convexHull(cv.findNonZero(zone)), 1)
    return zone > 0


def vacancy(zone, items, radius):
    left = zone.astype("B")
    for r, y, x in items:
        cv.circle(left, (int(x), int(y)), round(float(r) * 1.15), 0, -1)
    k = 2 * round(radius / 3) + 1
    return (
        cv.morphologyEx(
            left, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
        )
        > 0
    )


@dataclass
class Portions:
    region: np.ndarray
    zone: np.ndarray
    count: int
    ones: int
    model: tuple
    low: float
    high: float
    radius: float

    @classmethod
    def learn(cls, model, images, valid, seed):
        if model is None:
            return []
        fields = [field(im) for bank in (images, valid) for im in bank]
        result = []
        for region in model.masks:
            sets = [peaks(a, region) for a in fields]
            count = len(sets[0])
            if count < 2 or any(len(s) != count for s in sets):
                continue
            n = len(images)
            x = np.stack(
                [descriptors(im, s) for im, s in zip(images, sets[:n], strict=True)]
            )
            net = roles.partition(x, 2, seed)
            val = np.stack(
                [descriptors(im, s) for im, s in zip(valid, sets[n:], strict=True)]
            )
            totals = roles.probs(net, np.concatenate([x, val])).argmax(-1).sum(1)
            ones = int(np.median(totals[:n]))
            if ones in (0, count) or (totals == ones).mean() < 0.98:
                continue
            zone = footprint(sets[:n], region.shape)
            mass = [(a[zone] > 0).mean() for a in fields]
            radius = float(np.median([r for s in sets[:n] for r, _, _ in s]))
            result.append(
                cls(region, zone, count, ones, net, min(mass), max(mass), radius)
            )
        return result

    def violation(self, im, items, confirm):
        if len(items) != self.count:
            return None
        labels = roles.probs(self.model, descriptors(im, items)).argmax(-1)
        if labels.sum() == self.ones:
            return None
        if confirm:
            inner = roles.probs(self.model, descriptors(im, items, 1.0)).argmax(-1)
            if not np.array_equal(inner, labels):
                return None
        if labels.sum() in (0, self.count):
            return self.zone
        mask = np.zeros(self.zone.shape, "B")
        for (r, y, x), label in zip(items, labels, strict=True):
            if label == int(labels.sum() > self.ones):
                cv.circle(mask, (int(x), int(y)), round(float(r) * 1.13), 1, -1)
        return mask > 0

    def options(self, im, regional, fallback):
        a = field(im)
        items = peaks(a, self.region)
        mass = (a[self.zone] > 0).mean()

        def resize(mask):
            return (
                cv.resize(
                    mask.astype("B"), im.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )

        zone = resize(self.zone)
        prior = regional if regional.any() else fallback
        single = self.violation(im, items, False)
        confirmed = self.violation(im, items, True)
        linked = prior if confirmed is None else resize(confirmed)
        gaps = (
            resize(vacancy(self.zone, items, self.radius))
            if mass < self.low
            else linked
        )
        checked = gaps
        # Only reconsider a broad material warning confined to this inventory.
        if (
            confirmed is None
            and self.low <= mass <= self.high
            and regional[zone].mean() > 0.5
            and regional[~zone].sum() < 0.1 * zone.sum()
        ):
            checked = fallback
        return {
            "single": prior if single is None else resize(single),
            "paired": linked,
            "gaps": gaps,
            "checked": checked,
        }


@dataclass
class Inspector:
    base: grain.Inspector
    parts: list

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = grain.Inspector.learn(sources, images, valid, seed)
        return cls(base, Portions.learn(base.base.blends, images, valid, seed))

    def predict(self, image):
        if not self.parts or self.base.ingredients is None:
            return self.base.predict(image)
        regional = self.base.ingredients.predict(image)
        fallback = self.base.base.base.predict(image)
        return combine(self.parts, image, regional, fallback)["checked"]


def combine(parts, image, regional, fallback):
    prior = regional if regional.any() else fallback
    results = {"prior": prior}
    for part in parts:
        for name, mask in part.options(image, regional, fallback).items():
            if mask is not prior:
                results[name] = results.get(name, False) | mask
    for name in ("single", "paired", "gaps", "checked"):
        results.setdefault(name, prior)
    return results
