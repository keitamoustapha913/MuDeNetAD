"""Measure local color and texture novelty relative to learned material regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .patch_origin import inputs
from .region_scale import RegionScale


def features(image):
    patches = inputs(image)
    lab = cv.cvtColor(image, cv.COLOR_BGR2Lab).astype("f")
    moments = []
    for width in (5, 19, 45):
        mean = cv.blur(lab, (width, width))
        variance = cv.blur(lab * lab, (width, width)) - mean * mean
        moments.extend([mean[2::4, 2::4], np.log(1 + variance[2::4, 2::4].clip(0))])
    return np.dstack([patches, *moments])[::2, ::2].copy()


def peak_mask(field, shape):
    """Grow around a significant peak using its local, unsmoothed response."""
    score = field.max(2)
    y, x = np.unravel_index(score.argmax(), score.shape)
    if score[y, x] <= 1:
        return np.zeros(shape, bool)
    fine = field[:, :, 0]
    roi = np.s_[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
    i, j = np.unravel_index(fine[roi].argmax(), fine[roi].shape)
    i += max(0, y - 3)
    j += max(0, x - 3)
    _, labels = cv.connectedComponents(
        np.uint8(fine > min(0.95, max(0.65, 0.55 * fine[i, j])))
    )
    if not labels[i, j]:
        return np.zeros(shape, bool)
    mat = np.float32([[8, 0, 1.5], [0, 8, 1.5]])
    return cv.warpAffine(np.float32(labels == labels[i, j]), mat, shape[::-1]) > 0.5


@dataclass
class MaterialNovelty:
    labels: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    precision: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, origin, train, val):
        labels = origin.labels[::2, ::2]
        x = np.stack([features(im) for im in train])
        mu = x.mean(0)
        std = x.std(0)
        scale = std + np.median(std, axis=(0, 1)) * 0.2 + 0.01
        a = (x - mu) / scale
        cov = np.einsum("nhwi,nhwj->hwij", a, a, optimize=True) / len(x)
        precision = np.linalg.inv(cov + np.eye(x.shape[-1], dtype="f") * 0.1)
        obj = cls(labels, mu, scale, precision, np.zeros((len(origin.codes), 3)))
        held = np.stack([obj.fields(im) for im in val])
        for j in np.unique(labels):
            obj.limits[j] = held[:, labels == j].max((0, 1))
        return obj

    def fields(self, image):
        u = (features(image) - self.mean) / self.scale
        v = np.sqrt(np.einsum("hwi,hwij,hwj->hw", u, self.precision, u).clip(0))
        return np.dstack([cv.blur(v, (w, w)) for w in (1, 3, 7)])

    def masks(self, image):
        z = self.fields(image)
        shape = image.shape[:2]
        local = z / self.limits[self.labels].clip(1e-5)
        score = local.max(2)
        peak = np.unravel_index(score.argmax(), score.shape)
        area = (self.labels == self.labels[peak]).mean() * np.prod(shape)
        return (
            peak_mask(z / self.limits.max(0).clip(1e-5), shape),
            peak_mask(local, shape),
            area,
        )


def compare(before, global_mask, local, area):
    empty = not before.any()
    separate = local.any() and not (before & local).any() and local.sum() < area * 0.15
    return {
        "prior": before,
        "global": global_mask if empty else before,
        "local": local if empty else before,
        "resolved": local if empty or separate else before,
    }


@dataclass
class RegionNovelty:
    prior: RegionScale
    novelty: MaterialNovelty | None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = RegionScale.learn(train, val, seed)
        origin = prior.scan.origin
        return cls(
            prior,
            MaterialNovelty.learn(origin, train, val) if origin is not None else None,
        )

    def masks(self, image):
        before = self.prior.predict(image)
        if self.novelty is None:
            return dict.fromkeys(("prior", "global", "local", "resolved"), before)
        return compare(before, *self.novelty.masks(image))

    def predict(self, image):
        return self.masks(image)["resolved"]
