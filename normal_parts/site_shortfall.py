"""Measure a truncated part using its visible start and its intact partner."""

import numpy as np

from . import extent_dense
from .axis_balance import outline
from .paired_direction import sample
from .peak_set import gradient, scan
from .site_span_partner import predict

names = ("short_visible", "short_partner", "short_obstruction")


def align(twin, im, grid):
    centers = grid[:2, 24, 5]
    scale = twin.span.dense[3]
    angles = np.broadcast_to(np.arange(0, 360, 3), (2, 120))
    views, axes = sample(im, centers, scale, angles, compact=False)
    start = twin.head[2]
    stop = (start + twin.span.limits[0][0]) // 2
    profile = twin.templates[:, :, start:stop].mean((0, 2))
    votes = np.einsum(
        "ijkl,k->ij", views[:, :, :, start:stop].astype("f"), profile - profile.mean()
    )
    # A direction that crosses the other head may follow its shaft instead.
    distance = np.linalg.norm(
        axes[:, :, 24, start:stop] - centers[::-1, None, None], axis=-1
    )
    votes[distance.min(-1) < scale] = -np.inf
    if not np.isfinite(votes.max(1)).all():
        return None
    ids = np.arange(2)
    idx = votes.argmax(1)
    return axes[ids, idx], extent_dense.measure(twin.span.dense[2], views[ids, idx])


def obstruction(grid, expected, pop, peaks):
    # A strong compact detection inside the expected tip can fool the endpoint net.
    step = grid[24, 6] - grid[24, 5]
    unit = np.linalg.norm(step)
    if unit == 0:
        return None
    delta = peaks[: pop.count, 1:] - grid[24, 5]
    x = delta @ step / unit**2 + 5
    y = abs(delta @ (step[::-1] * [1, -1])) / unit
    radius = 2 * pop.radius / unit
    valid = (
        (peaks[: pop.count, 0] > pop.cutoff)
        & (y < pop.radius)
        & (x <= expected)
        & (x > expected - radius)
    )
    if not valid.any():
        return None
    return round(float(x[valid].min() - radius))


def options(twin, area, im, prior):
    unchanged = [prior] * len(names)
    if twin is None:
        return unchanged
    span = twin.span
    expected, tol, third = span.limits
    if twin.head[2] + 2 > expected[0] or prior.sum() > 6 * span.dense[3] ** 2:
        return unchanged
    record = extent_dense.observe(im, span.dense)
    scores, _, grid = record
    if len(scores) < 3 or scores[1] < span.weak or scores[2] > third:
        return unchanged
    if prior.any() and not np.array_equal(
        prior, extent_dense.outline(prior.shape, record, span.limits, span.dense[-1])
    ):
        return unchanged
    result = align(twin, im, grid)
    if result is None:
        return unchanged
    axes, lengths = result
    i = int(lengths.argmin())
    other = lengths[1 - i]
    group = int(abs(expected - other).argmin())
    if abs(expected[group] - other) > tol:
        return unchanged
    end = lengths[i]
    if end < twin.head[2] + tol:
        return unchanged
    learned = round(float(predict(span.partner, lengths)[i]))
    target = expected[abs(expected - learned).argmin()]
    if abs(target - learned) > 2 * tol:
        return unchanged
    learned = int(np.clip(learned, target - tol, target + tol))

    def mark(a, b):
        return outline(prior.shape, axes, twin.bounds, [(i, a, b)])

    if end < expected[0] - tol:
        neural = mark(end, learned)
        visible = mark(end, target)
        return [visible, neural, visible]
    if prior.any() or target != expected[0] or abs(end - target) > tol or area is None:
        return unchanged
    pop = area.inv.pop
    blocked = obstruction(
        axes[i], target, pop, scan(gradient(im), pop.radius, pop.count)
    )
    if blocked is None or blocked >= target - tol:
        return unchanged
    return [prior, prior, mark(blocked, target)]
