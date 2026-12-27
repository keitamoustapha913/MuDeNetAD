"""Reconsider failed directions and pairs of unexpectedly short parts."""

import numpy as np

from .mobile_extent import locate
from .paired_direction import sample
from .paired_extent import lengths
from .site_stem import stemangle


def alternative(observed, expected, tolerance):
    distance = abs(observed[:, None] - np.asarray(expected)).min(1)
    ok = np.flatnonzero(distance <= tolerance)
    return int(ok[0]) if len(ok) else None


def review(stem, im):
    pair = stem.pair
    model = pair.length.model
    points = locate(pair.detector, im)
    radius = pair.length.radius
    scores = stemangle(stem.template, im, points, radius, True)
    if scores.max(1).min() <= 0:
        return None
    top = scores.argmax(1)
    views, grid = sample(im, points[:2], radius, top[:, None] * 3, compact=False)
    views, grid = views[:, 0], grid[:, 0]
    observed = lengths(model.net, views[None])[0]
    short = model.expected[0]
    failed = np.flatnonzero(
        (observed < short * 0.35) | (observed > model.expected[1] + model.tolerance)
    )
    if len(failed):
        for i in failed:
            order = np.argsort(-scores[i])
            order = order[scores[i, order] > 0][:12]
            candidates, coords = sample(
                im, points[:2], radius, np.tile(order * 3, (2, 1)), compact=False
            )
            estimates = lengths(model.net, candidates.transpose(1, 0, 2, 3))[:, i]
            j = alternative(estimates, model.expected, model.tolerance)
            if j is None:
                return None
            observed[i] = estimates[j]
            views[i] = candidates[i, j]
            grid[i] = coords[i, j]
        kind = "retry"
    elif max(observed) < short - model.tolerance:
        kind = "short"
    else:
        return None
    fixes = model.intervals(observed)
    if not fixes:
        return None
    return kind, model.project(im.shape[:2], views, grid, observed, fixes, correct=True)


def refine(stem, image, prior, inventory):
    if stem is None or not prior.any():
        return prior
    option = review(stem, image)
    if option is None:
        return prior
    if option[0] == "retry":
        from . import extent_dense

        record = extent_dense.observe(image, inventory.dense)
        if record[0][2] > inventory.limits[2]:
            return prior
        original = extent_dense.outline(
            image.shape[:2], record, inventory.limits, inventory.dense[-1]
        )
        if not np.array_equal(prior, original) or not np.array_equal(
            prior, inventory.inspect(image)[1]
        ):
            return prior
    return option[1]
