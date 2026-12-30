"""Check whether two detections explain just one physical part."""

import cv2 as cv
import numpy as np

from . import site_pair_support, site_profile_inventory, site_template_completion


def strongest(record):
    _, ends, grids = record
    stop = np.clip(ends[0], 0, grids.shape[2] - 1)
    return grids[0, 24, [5, stop]]


def evidence(image, record, points, probability, inner, scale, width):
    """Measure what's left after accounting for the strongest detected segment."""
    segment = strongest(record)
    mask = np.zeros(inner.shape, "B")
    cv.line(mask, *np.rint(segment).astype(int), 1, round(1.9 * scale))
    covered = cv.resize(
        mask.astype("f"), probability.shape[::-1], interpolation=cv.INTER_AREA
    )
    mass = (probability * (1 - covered)).sum()
    texture = site_pair_support.residual(image, points, [segment], inner, scale, width)
    return np.array([mass, texture])


def fit(validation, records, result, scale, visibility, *, missing=None):
    points, limit, radius, _, _ = result
    shape = validation.shape[1:3]
    region = site_template_completion.enclosure(points[0], radius, shape)
    width = max(1, round(radius * shape[1] / 256))
    inner = cv.erode(region.astype("B"), np.ones((2 * width - 1,) * 2, "B")) > 0
    if not inner.any() or not len(validation):
        return None
    probabilities, predict = visibility
    reference = np.array(
        [
            evidence(im, rec, pts, prob, inner, scale, width)
            for im, rec, pts, prob in zip(
                validation, records, points[1], probabilities, strict=True
            )
        ]
    )
    minimum = reference.min(0)
    if minimum[1] <= 0 or (missing is None and minimum[0] <= 0):
        return None

    def review(i, image, record):
        pts = points[2][i]
        if not pts[-1, 2] <= limit < pts[-2, 2]:
            return None
        if missing is not None:
            segment = strongest(record)
            texture = site_pair_support.residual(
                image, pts, [segment], inner, scale, width
            )
            if texture < minimum[1] and missing(predict(image), record):
                return region
            return None
        if site_profile_inventory.distances(record)[0, 1] >= 1.5 * scale:
            return None
        remaining = evidence(image, record, pts, predict(image), inner, scale, width)
        return region if (remaining < minimum).all() else None

    return review
