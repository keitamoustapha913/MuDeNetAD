"""Estimate which patch boundary transfers best to simulated changes."""

from dataclasses import dataclass
from itertools import chain, repeat

import cv2 as cv
import numpy as np

from .patch_balance import BalancedPatches


def transfer(image, donor, rng):
    """Paste a soft-edged sample from another location in a normal image."""
    h, w = image.shape[:2]
    radius = int(np.exp(rng.uniform(np.log(5), np.log(min(h, w) / 8))))
    y, x = rng.integers(radius, [h - radius, w - radius])
    v, u = rng.integers(radius, [h - radius, w - radius])
    target = np.s_[y - radius : y + radius + 1, x - radius : x + radius + 1]
    patch = donor[v - radius : v + radius + 1, u - radius : u + radius + 1]
    mask = np.zeros((h, w), np.uint8)
    cv.ellipse(
        mask,
        (int(x), int(y)),
        (radius, int(rng.integers(3, radius + 1))),
        float(rng.uniform(0, 180)),
        0,
        360,
        1,
        -1,
    )
    alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), 1)[target][..., None]
    edited = image.copy()
    edited[target] = np.rint((1 - alpha) * image[target] + alpha * patch).astype(
        np.uint8
    )
    return edited, mask.astype(bool)


def evidence(detector, images, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for im in chain.from_iterable(repeat(images, 3)):
        edited, truth = transfer(im, images[rng.integers(len(images))], rng)
        masks = detector.masks(edited)
        stable, core = masks["stable"], masks["core"]
        if not stable.any():
            continue
        scores.append(
            [
                int(truth.sum()),
                int((stable & truth).sum()),
                int(stable.sum()),
                int((core & truth).sum()),
                int(core.sum()),
            ]
        )
    return scores


def choose(rows):
    if not rows:
        return "core"
    t, h, p, a, b = np.asarray(rows, dtype=float).T
    return "stable" if (h / (t + p)).mean() > (a / (t + b)).mean() else "core"


def nearby(rows, wide, core):
    """Estimate the preferred extent among similarly sized synthetic predictions."""
    if not rows or not wide:
        return "core"
    data = np.asarray(rows, dtype=float)
    sizes = np.log1p(data[:, [2, 4]])
    distance = np.linalg.norm(sizes - np.log1p([wide, core]), axis=1)
    count = int(np.ceil(np.sqrt(len(rows))))
    nearest = np.argsort(distance, kind="stable")[:count]
    return choose(data[nearest].tolist())


@dataclass
class ChosenPatches:
    detector: BalancedPatches
    trials: list

    @classmethod
    def learn(cls, train, val, seed):
        detector = BalancedPatches.learn(train, val, seed)
        return cls(detector, evidence(detector, train[2::3], seed))

    def predict(self, image, *, local=True):
        masks = self.detector.masks(image)
        mode = (
            nearby(self.trials, masks["stable"].sum(), masks["core"].sum())
            if local
            else choose(self.trials)
        )
        return masks[mode]


@dataclass
class AdaptiveFallback:
    """Infer a boundary from simulated patches before observing test images."""

    prior: object
    patches: ChosenPatches

    @classmethod
    def learn(cls, train, val, seed):
        from .material_exchange import ExchangeDetector

        return cls(
            ExchangeDetector.learn(train, val, seed),
            ChosenPatches.learn(train, val, seed),
        )

    def predict(self, image):
        prior = self.prior.predict(image, guard=True)
        return prior if prior.any() else self.patches.predict(image)
