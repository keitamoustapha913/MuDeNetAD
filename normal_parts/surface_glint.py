"""Find unusual reflections on exposed material between recurring parts."""

import cv2 as cv
import numpy as np

from . import interior_flow as flow
from . import interior_scales


def channels(image):
    return np.dstack(
        (
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1],
        )
    )


def limits(samples):
    """Estimate the bright, less saturated population from healthy pixels."""
    if len(samples) < 2:
        return None
    sat = samples[:, 1]
    centers = samples[[sat.argmin(), sat.argmax()]].astype("f")
    for _ in range(12):
        labels = ((samples[:, None] - centers) ** 2).sum(2).argmin(1)
        if labels.min() == labels.max():
            return None
        centers = np.array([samples[labels == j].mean(0) for j in range(2)], "f")
    low = centers[:, 1].argmin()
    if centers[low, 0] <= centers[1 - low, 0]:
        return None
    background = samples[labels == low]
    return np.percentile(background[:, 0], 1), np.percentile(background[:, 1], 95)


def field(image, inside, bounds, *, guard=True):
    gray, sat = cv.split(channels(image))
    exposed = (gray >= bounds[0]) & (sat <= bounds[1])
    clean = exposed
    if guard:
        # Fruit edges can create stronger responses than true highlights.
        clean = cv.erode(exposed.astype("B"), np.ones((9, 9), "B")) > 0
    gray = gray.astype("f")
    detail = gray - cv.GaussianBlur(gray, (0, 0), 2)
    response = cv.blur(np.where(inside & clean, detail.clip(0), 0), (5, 5))
    return response, exposed & inside


def supported(response, material, threshold):
    _, labels = cv.connectedComponents(material.astype("B"))
    selected = np.unique(labels[response > threshold])
    return np.isin(labels, selected[selected != 0])


def prepare(train, valid, mask):
    if not len(train) or not len(valid) or not mask.any():
        return None
    crop = flow.region(mask)
    part = mask[crop]
    margin = interior_scales.margin((im[crop] for im in train), part)
    if not margin or not part[::8, ::8].any():
        return None
    samples = np.concatenate(
        [channels(im[crop])[::8, ::8][part[::8, ::8]] for im in train]
    )
    bounds = limits(samples[::5])
    if bounds is None:
        return None
    inside = (cv.distanceTransform(part.astype("B"), cv.DIST_L2, 5) > margin / 3) & (
        flow.border_distance(part) > margin
    )

    return crop, inside, bounds


def fit(train, valid, mask, *, guard=True, seed=None, contrast=False):
    prepared = prepare(train, valid, mask)
    if prepared is None:
        return None
    crop, inside, bounds = prepared

    def score(im):
        return field(im[crop], inside, bounds, guard=guard)

    if seed is not None:
        from .reflection_context import learn

        score = learn(train, crop, inside, bounds, seed, contrast=contrast)
        if score is None:
            return None
    threshold = max(score(im)[0].max() for batch in (train, valid) for im in batch)
    if threshold <= 0:
        return None

    def predict(image, prior):
        if prior.any():
            return prior
        response, material = score(image)
        if response.max() <= threshold:
            return prior
        result = prior.copy()
        result[crop] = supported(response, material, threshold)
        return result

    return predict
