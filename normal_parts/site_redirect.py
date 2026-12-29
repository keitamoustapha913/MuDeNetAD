"""Re-estimate directions when two nearby anchors can explain the same shaft."""

import cv2 as cv
import numpy as np

from . import extent_dense
from .paired_direction import sample
from .site_stem import degree


def directions(points, angles, scale):
    axes = np.stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))], 2)
    delta = points[::-1] - points
    along = (axes * delta[:, None]).sum(2).clip(0, scale * 4)
    gap = np.linalg.norm(delta[:, None] - axes * along[:, :, None], axis=-1)
    return gap >= 1.5 * scale


def views(image, points, scale, angles):
    a = np.deg2rad(angles)
    axis = np.stack([np.cos(a), np.sin(a)], -1).astype("f")
    y, x = np.mgrid[-24:25:2, -10:100:4].astype("f")
    side = axis[:, :, None, None, ::-1] * np.float32([1, -1])
    coords = points[:, None, None, None, :2].astype("f") + (
        axis[:, :, None, None] * x[..., None] + side * y[..., None]
    ) * (scale / 20)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    grid = coords.astype("f").reshape(-1, x.shape[1], 2)
    return cv.remap(gray, grid, None, cv.INTER_LINEAR).reshape(coords.shape[:-1])


def aligned_pair(image, span, record, *, exclude=True):
    _, _, grid = record
    points = grid[:2, 24, 5]
    _, _, _, scale, patterns = span.dense
    angles = np.broadcast_to(np.arange(0, 360, 3), (2, 120))
    crops = views(image, points, scale, angles).astype("f")
    profile = patterns[0][::2, 18:46:2].mean(1)
    votes = crops[:, :, :, 9:23].mean(3) @ (profile - profile.mean())
    if exclude:
        valid = directions(points, angles, scale)
        if not valid.any(1).all():
            return None
        votes[~valid] = -np.inf
    chosen = votes.argmax(1) * 3
    aligned, axes = sample(image, points, scale, chosen[:, None], compact=False)

    change = abs((chosen - degree(grid[:2]) + 180) % 360 - 180).max()
    return aligned[:, 0], axes[:, 0], change


def realign(image, span, record, *, exclude=True):
    pair = aligned_pair(image, span, record, exclude=exclude)
    if pair is None:
        return None
    aligned, axes, change = pair
    ends = extent_dense.measure(span.dense[2], aligned)
    mask = extent_dense.outline(
        image.shape[:2],
        (record[0], ends, axes),
        span.limits,
        span.dense[-1],
        extra=False,
    )
    return change, mask


def review(image, span, prior, records, *, exclude=True):
    if len(records) != 4:
        return prior
    expected, _, third = span.limits
    reach = min(expected) * span.dense[3] / 10
    close = 0
    for scores, _, grid in records:
        if scores[2] > third:
            return prior
        close += np.linalg.norm(grid[0, 24, 5] - grid[1, 24, 5]) < reach
    if close < 3:
        return prior
    if prior.any():
        # The inventory's "union" can also refer to a compact-part or bag alarm.
        original = np.zeros_like(prior)
        for turn, record in enumerate(records):
            shape = np.rot90(prior, turn).shape
            mask = extent_dense.outline(shape, record, span.limits, span.dense[-1])
            original |= np.rot90(mask, -turn)
        if not np.array_equal(prior, original):
            return prior
    changed = 0
    regions = []
    for turn, record in enumerate(records):
        result = realign(np.rot90(image, turn), span, record, exclude=exclude)
        if result is None:
            return prior
        delta, mask = result
        changed += delta > 30
        if mask.any():
            regions.append(np.rot90(mask, -turn))
    if changed < 3 or len(regions) < 3:
        return prior
    proposal = np.sum(regions, axis=0) >= 2
    return proposal if proposal.any() else prior
