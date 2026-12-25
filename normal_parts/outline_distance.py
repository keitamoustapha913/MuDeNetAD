"""Fit normal silhouette variations while downweighting locally missing material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .gap_texture import grow
from .outline_completion import border, gray, reduce_field


def distance(image, threshold):
    foreground = np.uint8(reduce_field(gray(image) > threshold) > 0.5)
    inside = cv.distanceTransform(foreground, cv.DIST_L2, 5)
    outside = cv.distanceTransform(1 - foreground, cv.DIST_L2, 5)
    return (inside - outside).clip(-12, 12)


@dataclass
class OutlineDistance:
    threshold: float
    mean: np.ndarray
    basis: np.ndarray
    penalty: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, rank=4):
        threshold = float(
            np.quantile(np.concatenate([border(gray(im)) for im in train]), 0.997)
        )
        data = np.stack([distance(im, threshold) for im in train])
        mean = data.mean(0)
        band = abs(mean) < 9
        if not band.any() or rank < 1:
            return None
        _, singular, vectors = np.linalg.svd(
            data[:, band] - mean[band], full_matrices=False
        )
        if rank > len(singular) or singular[rank - 1] <= 1e-5:
            return None
        model = cls(
            threshold,
            mean,
            vectors[:rank].T.copy(),
            np.diag(len(train) * 4 / singular[:rank] ** 2),
            {},
        )
        for split in (train, val):
            for image in split:
                for name, (value, _) in model.proposals(image).items():
                    model.limits[name] = max(model.limits.get(name, 0.0), value)
        return model

    def estimate(self, image):
        band = abs(self.mean) < 9
        diff = distance(image, self.threshold)[band] - self.mean[band]
        weights = np.ones_like(diff)
        for _ in range(6):
            transpose = self.basis.T * weights
            coeff = np.linalg.solve(
                transpose @ self.basis + self.penalty, transpose @ diff
            )
            fit = self.basis @ coeff
            weights = 1 / (1 + ((diff - fit) / 1.25) ** 2)
        out = self.mean.copy()
        out[band] += fit
        return cv.resize(out, image.shape[1::-1])

    def proposals(self, image):
        depth = self.estimate(image)
        missing = (depth > 0) & (gray(image) <= self.threshold)
        n, labels = cv.connectedComponents(np.uint8(missing))
        scores = np.bincount(
            labels.ravel(), weights=(depth.clip(0, 5) ** 2).ravel(), minlength=n
        )
        scores[0] = 0
        blank = np.zeros_like(missing)
        result = {"depth": (0.0, blank), "texture": (0.0, blank)}
        lum = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        detail = cv.absdiff(lum, cv.GaussianBlur(lum, (7, 7), 1.5))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
        for idx in np.flatnonzero(scores > 1):
            mask = labels == idx
            edge = (cv.dilate(np.uint8(mask), kernel) > 0) & ~mask
            if not edge.any():
                continue
            score = float(scores[idx])
            roughness = float(detail[edge].mean())
            for key, value in [("depth", score), ("texture", score * roughness**4)]:
                if value > result[key][0]:
                    result[key] = (value, mask)
        return result

    def masks(self, image):
        return {
            key: grow(mask) if value > self.limits[key] else np.zeros_like(mask)
            for key, (value, mask) in self.proposals(image).items()
        }
