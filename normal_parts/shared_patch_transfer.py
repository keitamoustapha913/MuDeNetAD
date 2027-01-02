"""Contrast local color and texture with healthy measurements across products."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .shared_dense_scale import frame
from .shared_part_patch import model


def describe(image):
    small = frame(image, 160).astype("f") / 255
    mean = cv.blur(small, (3, 3))
    spread = np.sqrt(np.maximum(0, cv.blur(small * small, (3, 3)) - mean * mean))
    return np.dstack((mean, spread))


@dataclass
class Reference:
    center: np.ndarray
    transform: np.ndarray

    @classmethod
    def learn(cls, patches):
        center = patches.mean(0)
        x = (patches - center).transpose(1, 2, 3, 0)
        cov = (x @ x.swapaxes(-2, -1)) / len(patches)
        floor = np.diag(0.05 * np.diag(cov.mean((0, 1))) + 1e-5)
        return cls(center, np.linalg.inv(np.linalg.cholesky(cov + floor)))

    def residual(self, values):
        return np.einsum("...ij,...j->...i", self.transform, values - self.center)


def features(values):
    h, w, _ = values.shape
    y, x = np.indices((h, w), dtype="f")
    return np.dstack((values, x / w, y / h))


def sample(patches, reference):
    rng = np.random.default_rng(42)
    rows = []
    for p in patches:
        x = features(reference.residual(p) if reference else p).reshape(-1, 8)
        rows.append(x[rng.choice(len(x), 1024, replace=False)])
    return np.vstack(rows)


def fit(samples, seed, omit=None):
    if omit is not None and not 0 <= omit < len(samples):
        raise ValueError("Invalid held-out product")
    data = np.concatenate([x for i, x in enumerate(samples) if i != omit])
    return model(data, seed, flat=True)


def maps(patch, reference, networks):
    delta = reference.residual(patch)
    raw, normalized = features(patch), features(delta)
    fields = {"distance": np.linalg.norm(delta, axis=2)}
    for name, predict in networks.items():
        field = predict(raw if name.startswith("raw") else normalized)
        fields[name] = np.logaddexp(0, field)
    return {key: cv.blur(a, (3, 3)) for key, a in fields.items()}
