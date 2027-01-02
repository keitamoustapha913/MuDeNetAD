"""Recheck shortages using texture left after explaining the strongest part."""

import cv2 as cv
import numpy as np

from .shared_dense_spans import paint
from .shared_rhythm import SIDE, STEP


def centers(shape):
    y, x = np.mgrid[: shape[0], : shape[1]]
    # The span model sees the same photo at half resolution.
    return (np.stack([x, y], 2) * STEP + SIDE // 2) / 2


def project(points, part):
    a = np.deg2rad(part[5])
    axis = np.array([np.cos(a), np.sin(a)])
    delta = points - part[3:5]
    return delta @ axis, delta @ [-axis[1], axis[0]]


def length(part, sizes):
    return sizes[int(part[2] <= 0)]


def pitch(fields, rows, sizes, radius):
    grid = centers(fields[0].shape)
    samples = []
    for field, row in zip(fields, rows, strict=True):
        for part in row[:2]:
            along, across = project(grid, part)
            aligned = abs(np.cos(field[:, :, 1] - np.deg2rad(part[5]))) > 0.95
            interior = (
                (abs(across) < radius / 2)
                & (along >= radius)
                & (along < length(part, sizes) - radius / 2)
            )
            samples.extend(field[aligned & interior, 0])
    if not samples:
        return None
    median = np.median(samples)
    return int(np.floor(median)), int(np.ceil(median))


def remaining(field, part, points, space, sizes, bands, grid, inside):
    along, across = project(grid, part)
    radius = space.radius
    outside = (
        (abs(across) > radius)
        | (along < -radius)
        | (along > length(part, sizes) + radius / 2)
    )
    for x, y, _ in points:
        outside &= np.linalg.norm(grid - [x, y], axis=2) > radius
    frequency = field[:, :, 0].round()
    return int(
        np.sum(
            inside
            & outside
            & (frequency >= bands[0])
            & (frequency <= bands[1])
            & (field[:, :, 3] > 3)
        )
    )


def compare(fields, rows, compact, space, sizes, nt, held, prior, free):
    bands = pitch(fields[:nt], rows[:nt], sizes, space.radius)
    if bands is None or not np.isfinite(rows[:held]).all():
        return
    grid = centers(fields[0].shape)
    depth = cv.distanceTransform(space.region.astype("B"), cv.DIST_L2, 5)
    inside = depth[grid[:, :, 1].astype(int), grid[:, :, 0].astype(int)] > space.radius
    counts = np.array(
        [
            remaining(f, row[0], p, space, sizes, bands, grid, inside)
            for f, row, p in zip(fields, rows, compact, strict=True)
        ]
    )
    low = rows[:, 1, 0] < rows[:held, 1, 0].min()
    absent = counts == 0
    finite = np.isfinite(rows).all((1, 2))
    for name, flag in [("endpoint", low), ("texture", absent), ("joint", low & absent)]:
        out = list(prior)
        changed = []
        for i in np.flatnonzero((flag & finite)[held:]):
            if not prior[i].any():
                out[i] = free(i)
                changed.append(int(i))
        yield name, bands, changed, out


def distinct(masks):
    """Reject duplicate proposals when either part shares most of its pixels."""
    for i, mask in enumerate(masks):
        for other in masks[:i]:
            if 2 * (mask & other).sum() >= min(mask.sum(), other.sum()):
                return False
    return True


def surplus(rows, held, sizes, prior):
    """Allow a confident third part to supersede an earlier local warning."""
    limit = max(0, rows[:held, 2, 0].max())
    for name in ("unrestricted", "distinct"):
        out = list(prior)
        changed = []
        for i, row in enumerate(rows[held:]):
            if not np.isfinite(row).all() or row[2, 0] <= limit or row[:, 1].min() <= 0:
                continue
            masks = [
                paint(prior[i].shape, p, 0, length(p, sizes), int(p[6])) for p in row
            ]
            if name == "distinct" and not distinct(masks):
                continue
            short = row[:, 2] > 0
            majority = short.sum() > len(row) / 2
            result = np.logical_or.reduce(
                [m for m, s in zip(masks, short, strict=True) if s == majority]
            )
            if not np.array_equal(result, prior[i]):
                out[i] = result
                changed.append(i)
        yield name, changed, out
