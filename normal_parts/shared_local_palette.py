"""Learn color support in overlapping neighborhoods and segment unusual marks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, maximum_filter

from .shared_pigment import simulate, train

BINS = 32
COLORS = BINS**3
GRID = 8


def cells(shape):
    h, w = shape
    y = np.arange(h, dtype="i") * GRID // h
    x = np.arange(w, dtype="i") * GRID // w
    return (y[:, None] * GRID + x) * COLORS


def code(im):
    c = (im >> 3).astype("i")
    return (c[:, :, 0] * BINS + c[:, :, 1]) * BINS + c[:, :, 2]


def distance(count, minimum):
    if count.max() < minimum:
        return np.full(COLORS, np.sqrt(3) * (BINS - 1), "f")
    return (
        distance_transform_edt(count.reshape((BINS,) * 3) < minimum).astype("f").ravel()
    )


@dataclass
class Palette:
    location: np.ndarray
    whole: np.ndarray
    nearby: np.ndarray
    common: np.ndarray

    @classmethod
    def learn(cls, images):
        location = cells(images[0].shape[:2])
        hist = np.zeros(GRID**2 * COLORS, "i")
        for im in images:
            np.add.at(hist, (code(im) + location).ravel(), 1)
        counts = hist.reshape(GRID, GRID, COLORS)
        # Max keeps a color if it is frequent in at least one nearby cell.
        nearby = maximum_filter(counts, size=(3, 3, 1)).reshape(-1, COLORS)

        def table(minimum):
            return np.concatenate([distance(x, minimum) for x in nearby])

        return cls(location, distance(counts.sum((0, 1)), 1), table(1), table(10))

    def gaps(self, im, offset=(0, 0)):
        y, x = offset
        h, w = im.shape[:2]
        c = code(im)
        local = c + self.location[y : y + h, x : x + w]
        return np.stack([self.whole[c], self.nearby[local], self.common[local]])


def features(im, gaps):
    a = im.astype("f")
    residual = [(a - cv.blur(a, (w, w))).transpose(2, 0, 1) / 64 for w in (3, 11)]
    return np.concatenate([np.log1p(gaps), *residual])


def samples(ref, images, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for im in images:
        for _ in range(8):
            y, x = rng.integers(np.array(im.shape[:2]) - 47)
            crop, mask = simulate(im[y : y + 48, x : x + 48], rng)
            rows.append((features(crop, ref.gaps(crop, (y, x))), mask))
    return [
        torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*rows, strict=True)
    ]


def smooth(gaps):
    return np.stack([cv.blur(g, (5, 5)) for g in gaps[:2]])


def connected(mask, seeds):
    if not (mask & seeds).any():
        return np.zeros_like(mask)
    count, labels = cv.connectedComponents(mask.astype("B"))
    keep = np.zeros(count, bool)
    keep[labels[mask & seeds]] = True
    return keep[labels]


def fit(images, validation, seeds):
    ref = Palette.learn(images[:48])
    models = {seed: train([samples(ref, images[48:], seed)], seed) for seed in seeds}
    ref = Palette.learn(images)
    limits = np.max([smooth(ref.gaps(im)).max((1, 2)) for im in validation], 0)
    return ref, limits, models


@torch.no_grad()
def options(im, ref, limits, models):
    gaps = ref.gaps(im)
    full, local = smooth(gaps)
    global_mark = full > limits[0]
    nearby = local > limits[1]
    direct = connected(full > 0.5 * limits[0], global_mark)
    regional = connected(local > 0.5 * limits[1], nearby)
    evidence = (
        torch.from_numpy(features(im, gaps))[None]
        if (global_mark | nearby).any()
        else None
    )
    for seed, model in models.items():
        mask = (
            model(evidence)[0, 0].numpy() > 0
            if evidence is not None
            else np.zeros_like(nearby)
        )
        yield (
            seed,
            {
                "whole": direct,
                "local": regional,
                "neural_whole": connected(mask, global_mark),
                "neural_local": connected(mask, nearby),
                "neural_either": connected(mask, global_mark | nearby),
            },
        )
