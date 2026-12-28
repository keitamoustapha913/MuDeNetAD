"""Recheck isolated length alarms using independent full-shaft directions."""

import numpy as np

from . import extent_dense
from .paired_direction import sample
from .site_twin import independent, normalize, predict

names = ("recheck_profile", "recheck_template", "recheck_distinct", "recheck_extra")


def directions(twin, im, grid):
    centers = grid[:3, 24, 5]
    angles = np.broadcast_to(np.arange(0, 360, 3), (len(centers), 120))
    views, axes = sample(im, centers, twin.span.dense[3], angles, compact=False)
    lo = twin.head[2]
    short, long = twin.span.limits[0]
    # Fit the common shaft profile or the entire shaft including the endpoint.
    profile = twin.templates[:, :, lo:short].mean((0, 2))
    scores = np.einsum(
        "ijkl,k->ij", views[:, :, :, lo:short].astype("f"), profile - profile.mean()
    )
    hi = long + 8
    whole = np.einsum(
        "ijkl,nkl->ijn",
        normalize(views[:, :, ::2, lo:hi:2]),
        normalize(twin.templates[:, ::2, lo:hi:2]),
    ).max(2)
    ids = np.arange(len(centers))
    for votes in (scores, whole):
        idx = votes.argmax(1)
        crops = views[ids, idx]
        yield (
            axes[ids, idx],
            extent_dense.measure(twin.span.dense[2], crops),
            predict(twin.net, crops),
        )


def distinct(twin, shape, scores, axes, indices):
    masks = []
    keep = []
    for i, axis in enumerate(axes):
        if scores[i] < twin.span.weak:
            continue
        x, y = np.rint(axis[24, 5]).astype(int)
        if not (0 <= x < shape[1] and 0 <= y < shape[0]) or any(m[y, x] for m in masks):
            continue
        m = twin.shape(shape, axis, indices[i])
        if m.any() and independent([*masks, m]):
            keep.append(i)
            masks.append(m)
    return keep


def compare(twin, shape, scores, axes, lengths, logits):
    expected, tolerance, _ = twin.span.limits
    idx = abs(lengths[:, None] - expected).argmin(1)
    keep = distinct(twin, shape, scores, axes, idx)
    pair = keep[:2]
    if len(pair) != 2 or not np.ptp(idx[pair]):
        return 0
    if np.any(abs(lengths[pair] - expected[idx[pair]]) > tolerance):
        return 0
    if np.any(logits[pair] * (2 * idx[pair] - 1) <= -np.log(9)):
        return 0
    return len(keep)


def options(twin, debris, im, prior, earlier, dense):
    unchanged = [prior] * len(names)
    if (
        twin is None
        or twin.head[2] >= twin.span.limits[0][0]
        or earlier.any()
        or not prior.any()
        or not np.array_equal(prior, dense)
    ):
        return unchanged
    scores, _, grid = extent_dense.observe(im, twin.span.dense)
    if len(scores) < 3:
        return unchanged
    results = [
        compare(twin, prior.shape, scores, *r) for r in directions(twin, im, grid)
    ]
    clear = np.zeros_like(prior)
    out = [clear if n == 2 else prior for n in results]
    # Never dismiss an independent third part. Look for unexplained texture
    # that the original length alarm prevented the debris model from testing.
    best = max(results)
    out.append(clear if best == 2 else prior)
    if best == 3 and debris is not None:
        candidate = debris.options(im, clear)[-1]
        if candidate.any():
            return [*out, candidate]
    return [*out, out[-1]]
