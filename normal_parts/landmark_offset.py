"""Estimate local landmark displacements by perturbing normal component centers."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def descriptor(image, center, radius):
    side = max(2, round(3 * radius))
    view = cv.getRectSubPix(image, (side, side), tuple(map(float, center)))
    return cv.resize(view, (16, 16), interpolation=cv.INTER_AREA).ravel() / 255


@dataclass
class LandmarkOffset:
    mean: np.ndarray
    weights: np.ndarray

    @classmethod
    def learn(cls, components, train, seed):
        rng = np.random.default_rng(seed)
        features, targets = [], []
        for im in train:
            rows = components.locate(im)
            if rows is None:
                continue
            for x, y, r in rows:
                for delta in rng.normal(0, round(r) * 3 / 16, (6, 2)):
                    features.append(descriptor(im, [x, y] + delta, r))
                    targets.append(-delta)
        if not features:
            return None
        a = np.stack(features)
        mean = a.mean(0)
        a -= mean
        weights = np.linalg.solve(
            a.T @ a + 10 * np.eye(a.shape[1]), a.T @ np.stack(targets)
        )
        return cls(mean, weights)

    def refine(self, im, rows):
        if rows is None:
            return None
        v = np.stack([descriptor(im, p[:2], p[2]) for p in rows])
        result = rows.astype(float, copy=True)
        result[:, :2] += (v - self.mean) @ self.weights
        return result
