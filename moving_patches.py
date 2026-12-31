"""Discover repeated, independently moving patches in normal photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def thumbnail(image):
    h, w = image.shape[:2]
    scale = 192 / max(h, w)
    return cv.resize(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY),
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv.INTER_AREA,
    )


def seeds(image, r):
    # Favor local contrast that survives quarter-turn augmentation.
    size = 2 * r + 1
    if min(image.shape) < size:
        return
    crops = np.lib.stride_tricks.sliding_window_view(image, (size, size))
    pooled = sum(np.rot90(crops.astype("f"), i, axes=(2, 3)) for i in range(4)) / 4
    contrast = pooled.std((2, 3))
    y, x = np.where(
        (contrast == cv.dilate(contrast, np.ones((size, size), "B"))) & (contrast > 0)
    )
    for j in np.argsort(-contrast[y, x])[:10]:
        yield pooled[y[j], x[j]].astype("B")


def peaks(image, patch, limit=17):
    r = len(patch) // 2
    field = cv.matchTemplate(image, patch, cv.TM_CCOEFF_NORMED)
    y, x = np.where(field == cv.dilate(field, np.ones_like(patch)))
    rows = np.zeros((limit, 3))
    rows[:, 2] = -1
    used = 0
    for j in np.argsort(-field[y, x]):
        if field[y[j], x[j]] <= 0:
            break
        if np.any(np.max(abs(rows[:used, :2] - [x[j] + r, y[j] + r]), axis=1) <= r):
            continue
        rows[used] = x[j] + r, y[j] + r, field[y[j], x[j]]
        used += 1
        if used == limit:
            break
    return rows


def quality(rows, k):
    # A consistent gap rejects arbitrary cutoffs in the list of matches.
    if np.any(rows[:, k, 2] < 0):
        return 0.0
    gap = np.percentile(rows[:, k - 1, 2] - rows[:, k, 2], 20)
    if gap < 0.02:
        return 0.0
    xy = rows[:, :k, :2]
    dist = np.linalg.norm(xy[:, :, None] - xy[:, None], axis=-1)
    # Sorting removes dependence on rank, translation and global rotation.
    spread = np.std(np.sort(dist.reshape(len(dist), -1), axis=1), axis=0).mean()
    return float(gap * np.sqrt(k) * spread)


@dataclass
class Discovery:
    patch: np.ndarray
    count: int
    score: float

    @classmethod
    def fit(cls, images):
        if len(images) < 9:
            raise ValueError("Need at least nine normal images")
        sample = [thumbnail(im) for im in images[:33]]
        if any(im.shape != sample[0].shape for im in sample):
            raise ValueError("Expected a common aspect ratio")
        best = None
        for r in (4, 6, 8, 10):
            for patch in seeds(sample[0], r):
                rows = np.stack([peaks(im, patch) for im in sample[1:]])
                for k in range(2, rows.shape[1]):
                    score = quality(rows, k)
                    if score > 0 and (best is None or score > best.score):
                        best = cls(patch, k, score)
        return best

    def locate(self, image):
        small = thumbnail(image)
        rows = peaks(small, self.patch, self.count + 1)
        scale = np.array(image.shape[1::-1]) / np.array(small.shape[::-1])
        return (rows[: self.count, :2] + 0.5) * scale - 0.5, rows[:, 2]


def bands(image, points, radius):
    """Preserve local changes in brightness with distance from each match."""
    # Use at least one pixel per band on small images.
    r = max(8, radius)
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    bins = np.floor(np.hypot(y, x) * 8 / r)
    out = []
    for p in points:
        crop = cv.getRectSubPix(image, (2 * r + 1,) * 2, tuple(map(float, p)))
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
        out.append([f(gray[bins == i]) for i in range(8) for f in (np.mean, np.std)])
    return np.array(out)
