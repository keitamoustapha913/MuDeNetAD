"""Refine full variant warnings by tracking moving component edges."""

import cv2 as cv
import numpy as np

POLICIES = ("expanded", "edges", "extended", "detail", "matched")


def covers(images, boxes):
    """Match two parallel edges near each learned rectangle."""
    gradient = np.abs(np.diff(images.astype("f"), axis=1)).mean(3)
    result = np.zeros(images.shape[:3], bool)
    for x, y, w, h in boxes:
        radius = w // 4
        strength = gradient[:, :, x : x + w].mean(2)
        lo = max(0, y - radius)
        hi = min(strength.shape[1], y + h + radius)
        a, b = np.indices((hi - lo, hi - lo)) + lo
        valid = (b - a >= h * 0.9) & (b - a <= h * 1.35)
        if not valid.any():
            continue
        a, b = a[valid], b[valid]
        first, second = strength[:, a], strength[:, b]
        scores = np.minimum(first, second) + 0.25 * (first + second)
        for i, k in enumerate(scores.argmax(1)):
            result[i, a[k] + 1 : b[k] + 1, x : x + w] = True
    return result


def outline(spread, margin):
    """Compare the convex hull with a margin on its wider end."""
    hull = cv.convexHull(cv.findNonZero(spread.astype("B")))
    base = cv.fillConvexPoly(np.zeros(spread.shape, "B"), hull, 1) > 0
    extended = base.copy()
    y, x = np.nonzero(base)
    first, _, _, last = np.array_split(np.unique(y), 4)
    start = y.max() + 1 if base[last].sum() > base[first].sum() else y.min() - margin
    extended[max(0, start) : start + margin, x.min() : x.max() + 1] = True
    return base, extended


def compare(images, means, boxes, spread, h, guarded, supported):
    output = np.zeros((len(images) - h, len(POLICIES) - 1, *spread.shape), bool)
    if spread.any(1).sum() < 4:
        return output
    changed = supported.any((1, 2))
    complete = (supported == spread).all((1, 2))
    selected = complete | (~changed & (guarded == spread).all((1, 2)))
    if not selected.any():
        return output
    base, extended = outline(spread, boxes[:, 3].min() // 2)
    variation = means.std(0).mean(2)
    detail = np.zeros_like(spread)
    cutoff = np.percentile(variation[spread], 25)
    for x, y, w, d in boxes:
        area = np.s_[y : y + d, x : x + w]
        detail[area] = variation[area] > cutoff
    hidden = covers(images, boxes)

    def distance(i):
        visible = spread & ~hidden[i]
        if not visible.any():
            return np.inf
        delta = np.abs(images[i] - means).mean(3)
        return np.median(delta[:, visible], 1).min()

    limit = max(distance(i) for i in range(h))
    if not np.isfinite(limit):
        return output
    for i in np.flatnonzero(selected):
        visible = ~hidden[h + i]
        use_margin = complete[i] or distance(h + i) <= limit
        chosen = extended if use_margin else base
        output[i] = [
            base & visible,
            extended & visible,
            (extended & visible) | detail,
            (chosen & visible) | detail,
        ]
    return output
