"""Compare local color and texture to healthy patches on freely moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .extent_sets import proposals

STEP = 5


def features(im, w=19):
    b, g, r = cv.split(im.astype("f"))

    def avg(x):
        return cv.blur(x, (w, w))

    y = avg(g)

    def sd(x):
        return np.sqrt(np.maximum(0, avg(x * x) - avg(x) ** 2))

    grad = np.abs(g - cv.blur(g, (5, 5)))
    return np.stack(
        [
            y / 32,
            avg(r - g) / 4,
            avg(b - g) / 4,
            sd(g) / 16,
            sd(r - b) / 4,
            sd(r - g) / 4,
            avg(grad) / 5,
            avg((g > 220).astype("f")) * 5,
        ],
        -1,
    )


def memory(train, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for im in train:
        y = rng.integers(0, im.shape[0], 512)
        x = rng.integers(0, im.shape[1], 512)
        samples.append(features(im)[y, x])
    # Quantization retains rare combinations without storing repeated backgrounds.
    codes = np.unique(np.rint(np.vstack(samples) * 2).astype("i"), axis=0)
    return cKDTree(codes / 2)


def distances(tree, image):
    patches = features(image)[::STEP, ::STEP]
    return cv.blur(tree.query(patches, eps=0.15)[0], (3, 3))


def centered(rows, point, sizes, scale):
    if not len(rows):
        return False
    close = np.abs(rows[:, :1] - sizes).min(1) < scale * 0.5
    return bool((np.linalg.norm(rows[close, 2:4] - point, axis=1) <= scale).any())


def project(field, shape, threshold):
    # OpenCV places the first sample at half a stride. Restore its origin.
    offset = STEP // 2
    dense = cv.resize(field, None, fx=STEP, fy=STEP)[offset:, offset:]
    h, w = shape
    return np.pad(dense, ((0, offset), (0, offset)), mode="edge")[:h, :w] > threshold


def refine(prior, mask):
    area = mask.sum()
    if area >= prior.sum() * 0.75 or (prior & mask).sum() < area * 0.2:
        return prior
    # Separate outliers can be evidence for a larger inventory violation.
    if cv.connectedComponents(mask.astype("B"))[0] != 2:
        return prior
    return mask


@dataclass
class PatchMemory:
    tree: cKDTree
    limit: float
    boundary: float
    sizes: np.ndarray
    scale: float

    @classmethod
    def learn(cls, span, train, validation, seed):
        if span is None or not len(train) or not len(validation):
            return None
        tree = memory(train, seed)
        peaks = [distances(tree, im).max() for im in validation]
        scale = span.dense[3]
        return cls(
            tree,
            float(max(peaks)),
            float(np.median(peaks)),
            span.limits[0] * scale / 10,
            scale,
        )

    def predict(self, image, prior):
        field = distances(self.tree, image)
        if field.max() <= self.limit:
            return prior
        mask = project(field, prior.shape, self.boundary)
        if prior.any():
            return refine(prior, mask)
        y, x = np.unravel_index(field.argmax(), field.shape)
        point = np.array([x, y]) * STEP
        if centered(proposals(image), point, self.sizes, self.scale):
            return mask
        return prior
