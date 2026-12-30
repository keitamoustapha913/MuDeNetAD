"""Look for overlooked texture changes using disjoint healthy reference groups."""

import cv2 as cv
import numpy as np

from . import site_material_flow as flow
from .site_cell_palette import components

POLICIES = ("novelty", "one_group", "majority", "unanimous")


def distances(bank, query, regions):
    """Compare each patch with three nearby examples from the same material."""
    fields = np.zeros(query.shape[:-1], "f")
    for region in [*regions, ~regions.any(0)]:
        keys = bank[:, region].reshape(-1, bank.shape[-1])
        if len(keys) < 3:
            continue
        scale = keys.std(0).clip(0.01)
        cv.setRNGSeed(123)
        index = cv.flann_Index(
            np.ascontiguousarray(keys / scale), {"algorithm": 1, "trees": 2}
        )
        points = query[:, region].reshape(-1, query.shape[-1])
        _, squared = index.knnSearch(
            np.ascontiguousarray(points / scale), 3, params={"checks": 16}
        )
        fields[:, region] = np.sqrt(squared.mean(1)).reshape(len(query), -1)
    return fields


def agreement(fields):
    """Each vote must exceed its own validation ceiling at the same patch."""
    ordered = np.sort(fields, axis=0)
    return fields[0], ordered[1], ordered[0]


def fit(prepared):
    native, _, regions, bank, query, n, _ = prepared
    if len(bank) < 4:
        return None
    fields = [
        flow.calibrated(distances(bank[i::4], query, regions), regions, n, margin=2)
        for i in range(4)
    ]
    return native.shape[1:], agreement(fields)


def inspect(memory, occupied):
    shape, fields = memory
    for keep, *maps in zip(occupied, *fields, strict=True):
        if keep:
            yield (None,) * len(fields)
            continue
        masks = []
        for field in maps:
            if field.max() <= 1:
                masks.append(None)
                continue
            native = cv.resize(field, shape[::-1])
            masks.append(components(native, 0.99 * native.max(), 0.65))
        yield tuple(masks)
