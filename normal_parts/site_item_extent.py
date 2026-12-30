"""Re-estimate small warnings with a less peak-sensitive item likelihood map."""

import cv2 as cv
import numpy as np

from . import site_item_density as density
from . import site_item_tone as tone

POLICIES = ("layer_consensus", "positive_extent", "log_extent")


def pooled(raw, compress):
    values = raw.clip(0)
    if compress:
        values = np.log1p(values)
    for field in values.reshape(-1, 26, 26):
        cv.blur(field, (3, 3), dst=field)
    values[..., density.DISTANCE >= 10] = 0
    return values


def eligible(area, radius):
    return 0 < area < radius**2 / 2


def footprint(field):
    item, y, x = np.unravel_index(field.argmax(), field.shape)
    peak = field[item, y, x]
    if peak <= 0:
        return 0
    _, labels = cv.connectedComponents((field[item] > peak / 2).astype("B"))
    return np.count_nonzero(labels == labels[y, x])


def correlation_scale(held):
    """Estimate the Gaussian width from the 1/e autocorrelation distance."""
    power = np.square(held).sum()
    if not power:
        return 0.0
    previous = 1.0
    target = np.exp(-1)
    for lag in range(1, held.shape[-1]):
        horizontal = (held[..., lag:] * held[..., :-lag]).sum()
        vertical = (held[..., lag:, :] * held[..., :-lag, :]).sum()
        current = (horizontal + vertical) / (2 * power)
        if current < target:
            distance = lag - 1 + (previous - target) / (previous - current)
            return distance / 2
        previous = current
    return 0.0


def contour(field, ceiling, sigma):
    if not sigma or footprint(field) > ceiling:
        return field
    item = field.max(axis=(1, 2)).argmax()
    result = field.copy()
    result[item] = cv.GaussianBlur(field[item], (0, 0), sigma)
    return result


ADAPTIVE = (*POLICIES, "adaptive_extent")


def inspect(root, paths, areas, seed, *, adaptive=False):
    def describe(image, points, radius):
        return density.samples(image, points, radius, spare=False)

    changes = {}
    for bank, held, selected, radius, shape in tone.samples(
        root, paths, areas, describe, eligible=eligible
    ):
        query = np.stack(held + [v[1] for v in selected.values()])
        raw = tone.patch_scores(bank, query, seed)
        for j, compress in enumerate((False, True)):
            fields = pooled(raw, compress)
            controls = fields[: len(held)]
            limit = controls.max()
            if adaptive and compress:
                ceiling = max(map(footprint, controls))
                sigma = correlation_scale(controls)
            for i, field in zip(selected, fields[len(held) :], strict=True):
                if field.max() <= limit:
                    continue
                outlines = [field]
                if adaptive and compress:
                    outlines.append(contour(field, ceiling, sigma))
                for k, outline in enumerate(outlines, j):
                    mask = density.outline(
                        field, limit, selected[i][0], radius, shape, contour=outline
                    )
                    if mask is not None and mask.sum() > areas[i]:
                        changes[i, k] = changes.get((i, k), False) | mask
    for i in range(len(paths)):
        yield tuple(changes.get((i, j)) for j in range(3 if adaptive else 2))
