"""Find missing boundaries by predicting their appearance from neighboring cells."""

import itertools

import cv2 as cv
import numpy as np
import torch

from . import site_divider_context as context
from .site_cell_conservation import layout


def regions(cells, shape):
    """Sample narrow strips between nearby cells with overlapping facing sides."""
    radius = context.RADIUS
    for axis in (0, 1):
        height, width = shape[::-1] if axis else shape
        planes = cells.transpose(0, 2, 1) if axis else cells
        boxes = sorted(cv.boundingRect(c.astype("B")) for c in planes if c.any())
        for (x, y, w, h), (u, v, s, t) in itertools.combinations(boxes, 2):
            gap = u - x - w
            start = max(y, v)
            end = min(y + h, v + t)
            if gap < 0 or gap > min(w, s) / 2 or end - start < min(h, t) / 2:
                continue
            mid = round((x + w + u) * width / (2 * planes.shape[2]))
            lo = round(start * height / planes.shape[1])
            hi = round(end * height / planes.shape[1])
            if mid < radius or mid + radius >= width or hi - lo < 4:
                continue
            yield axis, slice(lo, hi), slice(mid - radius, mid + radius + 1)


@torch.no_grad()
def strength(model, raw, normalized):
    """Regress observed brightness on a profile predicted without this boundary."""
    result = []
    for j in range(normalized.shape[1]):
        masked = normalized.copy()
        masked[:, j] = 0
        expected = (
            model(torch.from_numpy(masked)).reshape(normalized.shape).numpy()[:, j]
        )
        centered = expected - expected.mean(-1, keepdims=True)
        slope = (centered * raw[:, j]).sum(-1) / np.square(centered).sum(-1).clip(0.01)
        result.append(np.median(slope, 1))
    return np.stack(result, 1)


def detect(train, val, test, regions, shape, seed):
    model = context.fit(train[1], seed)
    # A flat observed profile has zero slope. Require at least half the
    # contrast of the weakest healthy match, pooled over all boundaries.
    floor = min(strength(model, *part).min() for part in (train, val))
    if floor <= 0:
        return {}
    missing = strength(model, *test) < floor / 2
    masks = {}
    for i in np.flatnonzero(missing.any(1)):
        weak = missing[i]
        # Hide all suspected gaps together before drawing the expected dividers.
        prediction = context.predict(model, test[1][i], weak)
        masks[i] = context.outline(shape, regions, weak, prediction)
    return masks


def review(images, group):
    cells = layout(group, images[0], recover=True)
    if cells is None:
        return {}
    shape = images[0].shape[1:3]
    strips = list(regions(cells, shape))
    if len(strips) < 2:
        return {}
    parts = []
    for batch in images:
        raw = np.stack([context.raw_profiles(im, strips) for im in batch])
        parts.append((raw, context.normalize(raw)))
    return {
        (i, j): mask
        for j, seed in enumerate((42, 7))
        for i, mask in detect(*parts, strips, shape, seed).items()
    }
