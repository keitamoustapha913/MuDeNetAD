"""Compare the scale of unusual patches with the scale of material movement."""

import cv2 as cv
import numpy as np

from .site_exchange import outline
from .site_outlier import guards

STARTS = ("42", "7")


def movement(scores):
    x = np.asarray(scores, dtype=float)
    if x.ndim != 3 or len(x) != 2 or not np.isfinite(x).all():
        raise ValueError("Expected two finite transfer matrices")
    matrix = x.min(0)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
        raise ValueError("Expected finite square transfer matrices")
    np.fill_diagonal(matrix, -np.inf)
    i, j = np.unravel_index(matrix.argmax(), matrix.shape)
    return (max(i, j), min(i, j)), matrix[i, j], matrix[j, i]


def decide(size, area, peaks, spreads, active, strong, reverse, joint, method="joint"):
    if method not in ("joint", "expand", "shrink", "unguarded"):
        raise ValueError("Unknown scale check")
    if not size:
        return None
    if strong > 3:
        if (
            method != "shrink"
            and reverse > 0
            and size < joint
            and (
                method == "unguarded"
                or (joint < 2 * size and 3 * max(spreads) < 2 * size)
            )
        ):
            return "pair"
        return None
    if method == "expand" or size * 8 <= area:
        return None
    best = int(np.argmax(peaks))
    if not active and peaks[best] > 1 and 3 * spreads[best] < size:
        return "core"
    if min(peaks) > 1.1 and strong > max(peaks) and 3 * max(spreads) < size:
        return "patch"
    return None


def inspect(train, val, photos, prior, seed):
    from .discovery import appearance_modes
    from .site_balance import evidence
    from .site_exchange import measure
    from .site_hide import describe as thumbnail
    from .site_mix import describe
    from .site_outlier import measure as local
    from .site_route import discover_route

    if (
        discover_route(train, val)[0] != "spatial"
        or len(np.unique(appearance_modes(np.stack([thumbnail(im) for im in train]))))
        != 1
    ):
        yield from prior
        return
    x = np.stack([describe(im) for im in train])
    q = np.stack([describe(im) for batch in (val, photos) for im in batch])
    n = len(val)
    masks, scores = measure(x, q, n)
    if not scores:
        yield from prior
        return
    fields = [local(x, q, n, int(s), masks) for s in STARTS]
    peaks = np.stack([f.max((1, 2)) for f in fields], 1).astype(float).round(5)
    active, _ = guards(evidence(x, q, masks, n), scores, peaks.max(1))
    for k, (old, p, a) in enumerate(zip(prior, peaks, active, strict=True)):
        pair, strong, reverse = movement([scores[s][k] for s in STARTS])
        both = cv.resize(outline(masks, *pair), old.shape[::-1]) > 0.5
        maps = [cv.resize(f[k], old.shape[::-1]) for f in fields]
        patches = [v > 0.2 * f[k].max() for v, f in zip(maps, fields)]
        action = decide(
            int(old.sum()),
            old.size,
            p,
            [int(m.sum()) for m in patches],
            a,
            strong,
            reverse,
            int(both.sum()),
        )
        if action == "pair":
            yield both
        elif action == "patch":
            yield patches[STARTS.index(str(seed))]
        elif action == "core":
            j = p.argmax()
            yield maps[j] > 0.4 * fields[j][k].max()
        else:
            yield old
