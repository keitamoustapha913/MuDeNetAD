"""Stress-test completion with a known first patch and a separated color change."""

import cv2 as cv
import numpy as np


def simulate(image, model, rng):
    radius = model.width
    valid = model.region & (image.min(2) > model.cut + 16) & (image.max(2) < 240)
    size = 2 * radius + 1
    centers = np.argwhere(valid & (cv.blur(valid.astype("f"), (size, size)) > 0.5))
    if not len(centers):
        return None
    first = centers[rng.integers(len(centers))]
    far = centers[np.linalg.norm(centers - first, axis=1) > 4 * radius]
    if not len(far):
        return None
    second = far[rng.integers(len(far))]

    def patch(center):
        mask = np.zeros(valid.shape, "B")
        cv.circle(mask, tuple(center[::-1]), radius, 1, -1)
        return (mask > 0) & valid

    mark = patch(first)
    truth = mark | patch(second)
    shifted = image.copy()
    delta = rng.permutation([-16, 0, 16])
    shifted[truth] = (image[truth].astype(int) + delta).astype("B")
    return mark, truth, shifted


def probe(model, images, seed=17):
    rng = np.random.default_rng(seed)
    scores = []
    for image in images:
        case = simulate(image, model, rng)
        if case is None:
            continue
        mark, truth, shifted = case
        empty = np.zeros_like(mark)
        predicted = model.options(shifted, empty, mark)[-1]
        control = model.options(image, empty, mark)[-1]

        def dice(mask, truth=truth):
            return 200 * (mask & truth).sum() / (mask.sum() + truth.sum())

        scores.append(
            (
                dice(mark),
                dice(predicted),
                float((predicted & truth & ~mark).any()),
                float((control & ~mark).any()),
                int((control & ~mark).sum()),
            )
        )
    return np.asarray(scores)
