"""Learn surface relief from paired bright and dark strips on normal moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_curved as curved
from . import site_exposure


def relief(c, rng):
    """Simulate a shallow groove illuminated more strongly on one side."""
    y, x = np.indices(c.shape[:2]) - np.array(c.shape[:2])[:, None, None] / 2
    t = rng.uniform(-np.pi, np.pi)
    u = np.cos(t) * x + np.sin(t) * y + rng.uniform(-6, 6)
    v = np.cos(t) * y - np.sin(t) * x + rng.uniform(-8, 8)
    length = rng.uniform(6, 17)
    width = rng.uniform(1, 3)
    v += rng.uniform(-1, 1) * (u / length) ** 2
    a = np.clip((1 - np.abs(u) / length) * 4, 0, 1)
    light = np.exp(-0.5 * ((v - width * 0.65) / (width * 0.62)) ** 2)
    dark = np.exp(-0.5 * ((v + width * 0.65) / (width * 0.62)) ** 2)
    if rng.random() < 0.25:
        a *= 0
    d = a * (light * rng.uniform(15, 55) - dark * rng.uniform(15, 55))
    mask = np.clip((light + dark) * a, 0, 1).astype("f")
    return np.clip(c + d[..., None], 0, 255).astype("B"), mask


def responses(raw, weight):
    smooth = cv.blur(raw, (3, 3))
    return smooth, smooth * weight


def project(raw, score, limit):
    y, x = np.unravel_index(score.argmax(), score.shape)
    if score[y, x] <= limit:
        return np.zeros_like(raw, bool)
    _, labels = cv.connectedComponents((raw > 0.5).astype("B"))
    label = labels[y, x]
    return (labels == label) & (label != 0)


@dataclass
class Relief:
    support: object
    net: torch.nn.Module
    weight: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, train, validation, seed):
        support = site_exposure.discover(
            site_exposure.fit(site_exposure.downsample(train), seed), train
        )
        if support is None:
            return None
        a = [c for im in train for _, c in curved.crops(im, support)]
        b = [c for im in validation for _, c in curved.crops(im, support)]
        if not a or not b:
            return None
        masks = []

        def sample(c, rng):
            im, mask = relief(c, rng)
            masks.append(mask)
            return im, mask

        net = curved.fit(a, seed, steps=600, edit=sample)
        weight = np.sqrt(cv.GaussianBlur(np.mean(masks, 0), (0, 0), 4))
        limits = np.max(
            [
                [field.max() for field in responses(raw, weight)]
                for _, _, raw in curved.fields(net, a + b)
            ],
            0,
        )
        return cls(support, net, weight, limits)

    def options(self, image, prior):
        if prior.any():
            return prior, prior
        result = [np.zeros_like(prior), np.zeros_like(prior)]
        r = self.support.scale
        parts = list(curved.crops(image, self.support))
        predictions = curved.fields(self.net, [c for _, c in parts])
        for ((x, y), _), (_, _, raw) in zip(parts, predictions, strict=True):
            for out, score, limit in zip(
                result, responses(raw, self.weight), self.limits, strict=True
            ):
                mask = project(raw, score, limit)
                out[y - r : y + r, x - r : x + r] |= (
                    cv.resize(mask.astype("f"), (2 * r, 2 * r)) > 0.5
                )
        return tuple(result)

    def predict(self, image, prior):
        return self.options(image, prior)[1]
