"""Measure recovery of unseen synthetic changes on normal validation crops."""

import cv2 as cv
import numpy as np

from .strip_memory import valid
from .strip_practice import exercise
from .warning_cache import score


def control(axis, net, va):
    result = {}
    for kind in (0, 1, 2):
        rng = np.random.default_rng(2026)
        counts = []
        for sizes, images in va:
            if not valid(axis, sizes):
                continue
            for n, im in zip(sizes, images, strict=True):
                x, y = exercise(im, int(2 * n), rng, kind)
                mask = cv.resize(net.raw(x), (64, 48)) > 0
                counts.append(score(mask, y > 0.5))
        result[str(kind)] = counts
    return result


def summarize_control(record):
    from .verified_pair_results import validate

    if set(record) != {"0", "1", "2"} or len({len(v) for v in record.values()}) != 1:
        raise ValueError("Missing practice controls")
    result = {}
    for name, rows in record.items():
        for row in rows:
            validate(row, row[0])
            if name == "0" and row[0]:
                raise ValueError("Unexpected altered area on intact crop")
        t, h, p = map(sum, zip(*rows, strict=True))
        result[name] = {
            "crops": len(rows),
            "warnings": sum(v[2] > 0 for v in rows),
            "dice": 200 * h / (t + p) if t else None,
        }
    return result
