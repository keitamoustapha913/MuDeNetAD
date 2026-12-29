"""Reconcile ambiguous directions with length predictions from the other part."""

import numpy as np

from . import extent_dense, site_shortfall, site_twin
from .axis_balance import outline
from .site_span_partner import predict

METHODS = (
    "material_presence",
    "full_view",
    "partial_view",
    "continuous_partner",
    "direction_review",
)


def repairs(twin, shape, axes, lengths, indices):
    expected, tolerance, _ = twin.span.limits
    predictions = predict(twin.span.partner, lengths)
    continuous = []
    discrete = []
    for i in indices:
        estimate = predictions[i]
        target = expected[np.argmin(abs(expected - estimate))]
        start = min(lengths[i], expected[0])
        if abs(estimate - target) > 2 * tolerance or target - start <= tolerance:
            return None
        continuous.append((i, start, round(float(estimate))))
        discrete.append((i, start, target))
    return (
        outline(shape, axes, twin.bounds, continuous),
        outline(shape, axes, twin.bounds, discrete),
    )


def reversed_axis(before, after):
    a = before[24, 6] - before[24, 5]
    b = after[24, 6] - after[24, 5]
    return a @ b < 0


def review(twin, image):
    span = twin.span
    expected, tol, third = span.limits
    scores, ends, grid = extent_dense.observe(image, span.dense)
    if len(scores) < 3 or scores[1] < span.weak or scores[2] > third:
        return {}
    shape = image.shape[:2]
    result = {}
    if min(ends[:2]) <= twin.head[2] + tol:
        _, axes, views = site_twin.align(
            image, grid[:2], twin.templates, span.dense[3], wide=True
        )
        measured = extent_dense.measure(span.dense[2], views)
        if np.all(abs(measured - expected[0]) <= tol) and np.all(
            site_twin.predict(twin.net, views) < 0
        ):
            masks = repairs(twin, shape, axes, measured, range(2))
            if masks is not None:
                result["continuous_partner"], result["full_view"] = masks
                result["direction_review"] = masks[1]
                return result
    aligned = site_shortfall.align(twin, image, grid)
    if aligned is None:
        return result
    axes, measured = aligned
    i = int(measured.argmin())
    if (
        twin.head[2] + tol < measured[i] < expected[0] - tol
        and abs(measured[1 - i] - expected[1]) <= tol
        and reversed_axis(grid[i], axes[i])
    ):
        masks = repairs(twin, shape, axes, measured, [i])
        if masks is not None:
            result["continuous_partner"], result["partial_view"] = masks
            result["direction_review"] = masks[1]
    return result


def extend(root, previous, inventory):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(v["material_presence"]) for key in METHODS}
        for s, v in previous.items()
    }
    for s, (_, span) in inventory.items():
        if span is None:
            continue
        twin = site_twin.Twin.learn(span, load_normals(root / "train/good"), s)
        if twin is None:
            continue
        paths = sorted(root.glob("test/*/*.png"))
        for i, (path, row) in enumerate(
            zip(paths, result[s]["material_presence"], strict=True)
        ):
            image = read(path)
            choices = review(twin, image)
            if not choices:
                continue
            shape = image.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in choices.items():
                result[s][key][i] = (*row[:2], mask.sum(), row[3], (mask & truth).sum())
    return result
