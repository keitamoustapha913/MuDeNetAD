"""Review empty inventory predictions for unusual paired edges and color populations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_thread as thread
from .data import load_normals, read

POLICIES = ("scaled_direction", "global_pairs", "local_pairs", "excess", "extended")


def bins(image):
    b, g, r = cv.split(cv.blur(image, (5, 5)).astype("f"))
    light = (r + g + b) / 3
    x = np.clip((r - b) // 3 + 32, 0, 63)
    y = np.clip((2 * g - r - b) // 3 + 32, 0, 63)
    return (light // 16 * 4096 + x * 64 + y).astype("i")


def histogram(ids):
    return np.bincount(ids.ravel(), minlength=65536)


def excess(counts, reference):
    # Allow one smoothing window of slack before comparing populations.
    return np.maximum(counts - 2 * (reference + 25), 0)


def color_reference(train, valid):
    counts = np.stack([histogram(bins(im)) for im in train])
    second, top = np.partition(counts, -2, axis=0)[-2:]
    # A bin can exceed its reference only on the photo with its unique
    # maximum. The second largest value is then the leave-one-out maximum.
    limit = max(excess(row, second).sum() for row in counts)
    for image in valid:
        limit = max(limit, excess(histogram(bins(image)), top).sum())
    return top, limit


def extend(image, seed):
    b, g, r = cv.split(image.astype("f"))
    field = np.dstack((r - b, 2 * g - r - b))
    direction = field[seed].mean(0)
    strength = direction @ direction
    if strength < 1e-5:
        return seed
    along = cv.blur((field @ direction) / strength, (5, 5))
    _, labels = cv.connectedComponents((seed | (along > 0.5)).astype("B"))
    return np.isin(labels, np.unique(labels[seed]))


def color_masks(image, reference):
    top, limit = reference
    ids = bins(image)
    extra = excess(histogram(ids), top)
    if extra.sum() <= limit:
        return None, None
    seed = extra[ids] > 0
    return seed, extend(image, seed)


def inside(lines, region):
    # Midpoints in the half-resolution inventory support.
    x, y = np.rint((lines[:, :2] + lines[:, 2:]) / 4).astype(int).T
    return region[y.clip(0, region.shape[0] - 1), x.clip(0, region.shape[1] - 1)]


def maxima(scores, lines, region):
    return np.array(
        [scores.max(initial=0), scores[inside(lines, region)].max(initial=0)]
    )


@dataclass
class Strips:
    response: object
    frequency: np.ndarray
    region: np.ndarray
    limits: np.ndarray
    colors: tuple

    @classmethod
    def learn(cls, train, valid, region, seed):
        lines = [thread.segments(im) for im in train]
        frequency = thread.reference_lines(lines, train.shape[1:3])
        records = [
            (a, thread.describe(im, a, frequency))
            for im, a in zip(train, lines, strict=True)
        ]
        good = np.concatenate([x for _, x in records])
        rng = np.random.default_rng(42)
        fake = np.concatenate(
            [thread.examples(im, frequency, rng) for im in train[::2]]
        )
        if not len(good) or not len(fake):
            return None
        response = thread.fit([(good, fake)], seed)
        for im in valid:
            a = thread.segments(im)
            records.append((a, thread.describe(im, a, frequency)))
        limits = np.zeros(2)
        for a, x in records:
            if len(a):
                limits = np.maximum(
                    limits, maxima(thread.paired(response, a, x), a, region)
                )
        return cls(response, frequency, region, limits, color_reference(train, valid))

    def predict(self, image):
        lines = thread.segments(image)
        full = local = None
        if len(lines):
            scores = thread.paired(
                self.response, lines, thread.describe(image, lines, self.frequency)
            )
            if scores.max() > self.limits[0]:
                full = thread.trace(lines, scores.argmax(), image.shape[:2], scores)
            restricted = np.where(inside(lines, self.region), scores, 0)
            if restricted.max() > self.limits[1]:
                local = thread.trace(
                    lines, restricted.argmax(), image.shape[:2], scores
                )
        if local is not None:
            return full, local, local, local
        return full, None, *color_masks(image, self.colors)


def inspect(root, paths, areas, region, seed):
    model = Strips.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        region,
        seed,
    )
    if model is not None:
        for path, area in zip(paths, areas, strict=True):
            yield (None,) * 4 if area else model.predict(read(path))
