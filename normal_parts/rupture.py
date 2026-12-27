"""Learn surface disruptions with paired light and shadow on normal crops."""

from functools import partial

import cv2 as cv
import numpy as np
import torch

from .blemish import field, region
from .flank import features, learn


def disrupt(crop, rng, *, paired=True):
    n = len(crop)
    y, x = np.indices((n, n), dtype="f")
    y, x = y - rng.uniform(0.25, 0.75) * n, x - rng.uniform(0.25, 0.75) * n
    angle = rng.uniform(-np.pi, np.pi)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    length = rng.uniform(6, n * 0.65)
    width = rng.uniform(1, min(16, length))
    noise = cv.resize(
        rng.standard_normal((8, 8)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    v += noise * rng.uniform(0, 2)
    d = np.hypot(u / length, v / width)
    alpha = cv.GaussianBlur(np.float32(d < 1), (7, 7), rng.uniform(0.4, 1.4))
    kind = rng.integers(4)
    if kind == 0:
        surface = crop.astype("f") * rng.uniform(0.45, 0.9) + rng.uniform(10, 65)
    elif kind == 1:
        surface = np.flip(crop, axis=1).astype("f")
    else:
        side = np.tanh(v / width * 3)
        shade = rng.uniform(-65, 30) + (
            side if paired else np.sign(np.sin(angle))
        ) * rng.uniform(25, 95)
        surface = crop.astype("f") + shade[..., None] + rng.uniform(-30, 30, (1, 1, 3))
    changed = crop + alpha[..., None] * (surface.clip(0, 255) - crop)
    return np.uint8(changed), alpha


def fit(train, mask, seed, *, paired=True):
    rng = np.random.default_rng(seed)
    y, x = np.where(mask)
    idx = rng.integers(len(y), size=len(train) * 12)
    top = (y[idx] - 32).clip(0, mask.shape[0] - 64)
    left = (x[idx] - 32).clip(0, mask.shape[1] - 64)
    crops = np.stack(
        [
            train[j % len(train), a : a + 64, b : b + 64]
            for j, (a, b) in enumerate(zip(top, left, strict=True))
        ]
    )
    return learn(crops, seed, steps=1100, damage=partial(disrupt, paired=paired))


@torch.no_grad()
def response(net, image, mask):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    return field(net, mask, image, encode=features)[y : y + h, x : x + w]


def average(nets, image, mask):
    return np.mean([response(net, image, mask) for net in nets], axis=0)


def measure(f):
    _, labels = cv.connectedComponents(np.uint8(f > 0))
    sums = np.bincount(labels.ravel(), weights=f.ravel())
    sums[0] = 0
    j = int(sums.argmax())
    return float(sums[j]), (labels == j) & (f > 0)


def limits(cal):
    a = np.asarray(cal)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not len(a)
        or not np.isfinite(a).all()
        or a.min() < 0
    ):
        raise ValueError("Invalid normal calibration")
    return a.max(0)


def calibrate(fields):
    bias = np.maximum(0, cv.blur(np.mean(fields, axis=0), (15, 15)) + 2)
    return bias, [[measure(f)[0], measure(f - bias)[0]] for f in fields]


class Surface:
    @classmethod
    def learn(cls, train, val, seeds, *, paired=True):
        mask = region(train)
        if mask is None:
            return None
        self = cls()
        self.mask = mask
        self.nets = [fit(train, mask, seed, paired=paired) for seed in seeds]
        self.bias, self.cal = calibrate([average(self.nets, im, mask) for im in val])
        self.limits = limits(self.cal)
        return self

    def predict(self, image, prior):
        if prior.any():
            return prior
        f = average(self.nets, image, self.mask)
        score, outline = measure(f - self.bias)
        if score <= self.limits[1]:
            return prior
        out = np.zeros_like(prior)
        x, y, w, h = cv.boundingRect(np.uint8(self.mask))
        out[y : y + h, x : x + w] = outline
        return out
