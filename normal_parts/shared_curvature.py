"""Trace narrow extensions and check weak neural color warnings on a held-out palette."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import uniform_filter1d

from . import shared_chips as previous
from .shared_pigment import Detail, evidence, palette
from .shared_ridge import Ridge, support, views


def trace(signal):
    """Dynamic programming with a quadratic cost for lateral jumps."""
    values = uniform_filter1d(signal, 3, axis=1, mode="constant")
    rows = np.arange(values.shape[1]) - values.shape[1] // 2
    penalty = 0.7 * (rows[:, None] - rows[None, :]) ** 2
    best = values[:, :, 0] - 0.03 * rows[None, :] ** 2
    history = []
    for column in range(1, values.shape[2]):
        scores = best[:, :, None] - penalty
        history.append(scores.argmax(1))
        best = scores.max(1) + values[:, :, column]
    j = best.argmax(1)
    result = [j]
    for step in reversed(history):
        j = step[np.arange(len(values)), j]
        result.append(j)
    return rows[np.stack(result[::-1], axis=1)]


def excursion(paths):
    """How far does the middle travel outside the interval between the ends?"""
    n = paths.shape[1] // 6
    first = paths[:, :n].mean(1)
    last = paths[:, -n:].mean(1)
    middle = paths[:, 2 * n : -2 * n].mean(1)
    return np.maximum(
        0,
        np.maximum(np.minimum(first, last) - middle, middle - np.maximum(first, last)),
    )


def tracks(ridge, image):
    pairs = list(views(image, ridge.model))
    if not pairs:
        return
    response = (
        np.array([[v[3] for v in pair] for pair in pairs]) @ ridge.weights
        - ridge.offset
    )
    sides = support(response > 0.3).argmax(1)
    chosen = response[np.arange(len(pairs)), sides]
    size = chosen.shape[1]
    center = 2 * (size // 4)
    half = size // 4
    signal = np.clip(
        chosen[:, center - half : center + half + 1, : size - 12] - 0.25, 0, 1
    )
    paths = trace(signal)
    for i, score in enumerate(excursion(paths)):
        yield score, paths[i], pairs[i][sides[i]][2], size


def band(path, size, mat, shape):
    y, x = np.indices((size, size))
    y -= 2 * (size // 4)
    h = np.interp(x, np.arange(len(path)), path)
    region = (
        (y >= np.minimum(0, h)) & (y <= np.maximum(0, h)) & (x >= 1) & (x <= size - 8)
    )
    return cv.warpAffine(region.astype("f"), mat, shape[::-1]) > 0.4


def energy(ref, image):
    field = evidence(ref, image)
    return float(np.sum(field * field))


@dataclass
class Curvature:
    ridge: Ridge
    detail: Detail
    ref: np.ndarray
    color_limit: float
    curve_limit: float

    @classmethod
    def learn(cls, ridge, detail, images, valid):
        if ridge is None or detail is None or len(images) < 2 or not len(valid):
            return None
        split = len(images) // 2
        ref = palette(images[:split])
        limit = max(energy(ref, im) for im in (*images[split:], *valid))
        curve = max(
            (s for im in (*images, *valid) for s, *_ in tracks(ridge, im)), default=None
        )
        return None if curve is None else cls(ridge, detail, ref, 2 * limit, curve)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "color", "curve", "complete"), prior)
        if prior.sum() >= 0.1 * self.ridge.model.parts.typical:
            return result
        if prior.any() and energy(self.ref, image) < self.color_limit:
            neural = dict(self.detail.options(image)).get("network")
            if neural is not None and np.array_equal(prior, neural):
                result["color"] = result["complete"] = np.zeros_like(prior)
        region = np.zeros_like(prior)
        for score, path, mat, size in tracks(self.ridge, image):
            if score > self.curve_limit:
                region |= band(path, size, mat, prior.shape)
        if region.any():
            result["curve"] = prior | region
            result["complete"] = result["color"] | region
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    review: Curvature | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        if base.chips is None:
            return cls(base, None)
        ridge_inspector = base.base.base
        return cls(
            base,
            Curvature.learn(
                ridge_inspector.ridge,
                ridge_inspector.base.surface.detail,
                images,
                valid,
            ),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.review is None
            else self.review.options(image, prior)["complete"]
        )
