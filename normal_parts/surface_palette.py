"""Tighten an existing surface prediction using normal material colors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def bins(image):
    high = image.max(axis=-1).astype(np.int32)
    return 256 * high + (high - image.min(axis=-1))


def density(mask):
    return int(
        cv.boxFilter(
            mask.astype("B"),
            cv.CV_32S,
            (15, 15),
            normalize=False,
            borderType=cv.BORDER_CONSTANT,
        ).max()
    )


def learn_limit(model, train):
    """Bound the amount of trimming seen on known exact synthetic outlines."""
    rng = np.random.default_rng(952)
    centers = np.argwhere(
        cv.erode(
            model.area.astype("B"),
            np.ones((51, 51), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    )
    if not len(centers):
        return 0.0
    fractions = []
    for im in train[:: max(1, len(train) // 96)]:
        y, x = centers[rng.integers(len(centers))]
        truth = np.zeros(model.area.shape, "B")
        axes = (int(rng.integers(12, 21)), int(rng.integers(7, 13)))
        cv.ellipse(
            truth, (int(x), int(y)), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1
        )
        alpha = cv.GaussianBlur(truth.astype("f"), (5, 5), 0.9)[..., None]
        # Random smooth grayscale variation is independent of the test controls.
        texture = cv.resize(
            rng.uniform(30, 225, (16, 16)).astype("f"),
            truth.shape[::-1],
            interpolation=cv.INTER_LINEAR,
        )
        edited = np.rint((1 - alpha) * im + alpha * texture[..., None]).astype("B")
        out = model.candidate(edited, truth > 0)
        if out.sum() < truth.sum():
            fractions.append(float(out.sum() / truth.sum()))
    return min(fractions, default=0.0)


@dataclass
class Palette:
    area: np.ndarray
    counts: np.ndarray
    limit: int
    retained_limit: float = 0.0

    @classmethod
    def fit(cls, train, valid, area):
        counts = np.zeros(256**2, np.int64)
        for im in train:
            counts += np.bincount(bins(im[area]), minlength=len(counts))
        limit = max(density((counts[bins(im)] == 0) & area) for im in valid)
        model = cls(area, counts, limit)
        model.retained_limit = learn_limit(model, train)
        return model

    def refine(self, image, prior):
        out = self.candidate(image, prior)
        if out is prior or out.sum() >= self.retained_limit * prior.sum():
            return prior
        # A reflective insert should have more brightness variation than
        # the surrounding material we are about to discard.
        value = image.max(axis=2)
        return out if value[out].std() > value[prior & ~out].std() else prior

    def candidate(self, image, prior):
        if not prior.any():
            return prior
        freq = self.counts[bins(image)]
        unknown = (freq == 0) & self.area & prior
        if density(unknown) <= self.limit:
            return prior
        z = cv.GaussianBlur(np.log1p(freq).astype("f"), (5, 5), 1)
        values = z[prior]
        scaled = cv.normalize(values, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
        _, selected = cv.threshold(scaled, 0, 1, cv.THRESH_OTSU | cv.THRESH_BINARY_INV)
        candidate = np.zeros_like(prior)
        candidate[prior] = selected.ravel() > 0
        n, ids = cv.connectedComponents(candidate.astype("B"))
        keep = np.bincount(ids[unknown], minlength=n) > 0
        keep[0] = False
        out = keep[ids]
        return out if out.any() else prior
