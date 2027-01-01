"""Learn where the color of a narrow connection is visible in paired components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_curvature as previous
from .shared_pairspan import Inspector as PairInspector
from .shared_pairspan import PairSpan


def observe(image, pair):
    points = pair.points(image)
    if len(points) != 2:
        return None
    p = points * image.shape[1] / 160
    delta = p[1] - p[0]
    distance = np.linalg.norm(delta)
    if distance < 40:
        return None
    axis = delta / distance
    normal = np.array([-axis[1], axis[0]])
    x = np.arange(-round(0.18 * distance), round(0.18 * distance) + 1)
    y = np.arange(-round(0.42 * distance), round(0.42 * distance) + 1)
    coords = p.mean(0) + x[:, None] * axis + y[:, None, None] * normal
    patch = cv.remap(image, coords.astype("f"), None, cv.INTER_LINEAR)
    field = cv.erode(patch.max(2), np.ones((7, 7), "B"))
    color = np.median(patch[field.argmax(0), np.arange(len(x))], 0)
    near = np.linalg.norm(patch.astype("f") - color, axis=2) < 35
    cover = cv.erode(near.astype("B"), np.ones((3, 3), "B")).any(0).mean()
    return color, cover, p


def ends(image, observation):
    color, _, p = observation
    axis = p[1] - p[0]
    axis = axis / np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    for sign, origin in zip((-1, 1), p, strict=True):
        outward = axis * sign
        coords = (
            origin
            + np.arange(-65, 75)[:, None] * outward
            + np.arange(-95, 96)[:, None, None] * normal
        )
        field = cv.remap(image, coords.astype("f"), None, cv.INTER_LINEAR)
        support = (
            np.linalg.norm(field[:, 5:35].astype(float) - color, axis=2) < 75
        ).sum(1)
        if support.max() < 5:
            continue
        row = cv.blur(support.astype("f")[:, None], (1, 9))[:, 0].argmax()
        yield field, row, origin, outward, normal


def association(colors, patches):
    """Fraction of variance explained by link color at each aligned pixel."""
    x = colors.astype(float) - colors.mean(0)
    y = (patches.astype(float) - patches.mean(0)).reshape(len(x), -1)
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]

    def power(values):
        return values.reshape(patches.shape).var(0).sum(2)

    return power(fitted) / np.maximum(power(y), 1e-8)


def trace(image, observation, radius):
    color, _, p = observation
    near = np.linalg.norm(image.astype("f") - color, axis=2) < 75
    mask = cv.morphologyEx(near.astype("B"), cv.MORPH_OPEN, np.ones((3, 3), "B"))
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    raw = labels == 1 + stats[1:, 4].argmax()
    y, x = np.where(raw)
    delta = p[1] - p[0]
    distance = np.linalg.norm(delta)
    axis = delta / distance
    axes = np.array([axis, [-axis[1], axis[0]]])
    a, b = ((np.c_[x, y] - p.mean(0)) @ axes.T).T
    keep = abs(a) < 0.48 * distance
    for _ in range(3):
        if keep.sum() < 20 or np.ptp(a[keep]) < 0.5 * distance:
            return None
        fit = np.polynomial.Polynomial.fit(a[keep], b[keep], 4)
        keep = (abs(b - fit(a)) < radius) & (abs(a) < 0.48 * distance)
    if keep.sum() < 20:
        return None
    start, stop = np.percentile(a[keep], [0.5, 99.5])
    if stop - start < 0.5 * distance:
        return None
    u = np.arange(np.floor(start - 4), np.ceil(stop + 4) + 1)
    path = p.mean(0) + np.c_[u, fit(u)] @ axes
    line = np.zeros_like(mask)
    cv.polylines(line, [np.rint(path).astype("i")], False, 1, 2 * (radius - 1))
    return raw, line > 0


@dataclass
class Conduit:
    pair: PairSpan
    colors: np.ndarray
    limit: float
    template: np.ndarray
    radius: int
    terminal: np.ndarray

    @classmethod
    def learn(cls, pair, images, valid):
        if pair is None or not len(images) or not len(valid):
            return None
        samples = []
        patches = []
        targets = []
        for image in images:
            obs = observe(image, pair)
            if obs is None:
                return None
            samples.append(obs[0])
            for field, row, *_ in ends(image, obs):
                if 16 <= row < len(field) - 16:
                    patches.append(field[row - 16 : row + 17])
                    targets.append(obs[0])
        if len(patches) < len(images):
            return None
        colors = np.stack(samples)
        held = [observe(im, pair) for im in valid]
        if any(o is None for o in held):
            return None
        limit = max(np.linalg.norm(colors - o[0], axis=1).min() for o in held)
        bank = np.stack(patches)
        response = association(np.stack(targets), bank)
        _, _, stats, _ = cv.connectedComponentsWithStats((response > 0.2).astype("B"))
        exposed = [s for s in stats[1:] if s[0] == 0]
        inside = [s for s in stats[1:] if s[0] > 65 and s[4] > 30]
        if not exposed or not inside:
            return None
        radius = max(2, round(max(exposed, key=lambda s: s[4])[3] / 2))
        x, y, w, h, _ = max(inside, key=lambda s: s[4])
        terminal = np.array(
            [[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]]
        ) - [65, 16]
        return cls(
            pair, colors, 2 * limit, np.median(bank, 0).astype("f"), radius, terminal
        )

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "raw", "exposed", "complete"), prior)
        obs = observe(image, self.pair)
        if (
            obs is None
            or prior.all()
            or obs[1] <= 0.5
            or np.linalg.norm(self.colors - obs[0], axis=1).min() <= self.limit
        ):
            return result
        traced = trace(image, obs, self.radius)
        if traced is None:
            return result
        result["raw"], result["exposed"] = traced
        combined = traced[1].astype("B")
        for field, row, origin, outward, normal in ends(image, obs):
            if row < 32 or row + 32 >= len(field):
                continue
            crop = field[row - 32 : row + 33, 55:130].astype("f")
            score = cv.matchTemplate(
                crop, self.template[:, 60:125], cv.TM_CCOEFF_NORMED
            )
            score -= 0.1 * ((np.arange(33)[:, None] - 16) / 16) ** 2
            y, x = np.unravel_index(score.argmax(), score.shape)
            polygon = self.terminal + [x - 5, row + y - 16 - 95]
            xy = origin + polygon @ np.stack([outward, normal])
            cv.fillConvexPoly(combined, np.rint(xy).astype("i"), 1)
        result["complete"] = combined > 0
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    conduit: Conduit | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        current = base
        while current is not None and not isinstance(current, PairInspector):
            current = getattr(current, "base", None)
        return cls(
            base, Conduit.learn(current.pair, images, valid) if current else None
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.conduit is None
            else self.conduit.options(image, prior)["complete"]
        )
