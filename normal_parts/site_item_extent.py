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


def inspect(root, paths, areas, seed):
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
            limit = fields[: len(held)].max()
            for i, field in zip(selected, fields[len(held) :], strict=True):
                mask = density.outline(field, limit, selected[i][0], radius, shape)
                if mask is not None and mask.sum() > areas[i]:
                    changes[i, j] = changes.get((i, j), False) | mask
    for i in range(len(paths)):
        yield changes.get((i, 0)), changes.get((i, 1))
