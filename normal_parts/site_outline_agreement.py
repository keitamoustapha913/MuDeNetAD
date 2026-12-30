"""Refine existing material warnings only with supporting image evidence."""

import cv2 as cv
import numpy as np

from .data import read

POLICIES = ("dim_color_span", "unconditional_cut", "consistent_cut")


def strip(im, mask):
    """Estimate parallel sides from median brightness across a long highlight."""
    points = np.column_stack(np.where(mask))[:, ::-1]
    if len(points) < 3:
        return None
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[0] <= 0 or values[1] < 36 * values[0]:
        return None
    center = points.mean(0)
    along = (points - center) @ axes[:, 1]
    d, t = np.mgrid[-40:41, round(along.min()) : round(along.max()) + 1]
    grid = (center + d[..., None] * axes[:, 0] + t[..., None] * axes[:, 1]).astype("f")
    if np.any(grid < 0) or np.any(grid > np.array(im.shape[1::-1]) - 1):
        return None

    def warp(a):
        return cv.remap(a.astype("f"), grid, None, cv.INTER_LINEAR)

    light = np.median(warp(im).mean(2), axis=1)
    coverage = warp(mask).mean(1)
    bounds = []
    for sign in (-1, 1):
        profile = light[40::sign]
        outside = np.flatnonzero(coverage[40::sign] < 0.1)
        if not len(outside) or outside[0] + 5 > len(profile):
            return None
        start = outside[0]
        background = np.median(profile[start : start + 5])
        if profile[0] < background + 30:
            return None
        edge = np.flatnonzero(profile <= background + 5)[0]
        bounds.append(40 + sign * edge)
    lo, hi = bounds
    corners = grid[[lo, hi, hi, lo], [0, 0, -1, -1]]
    # Preserve half-pixel endpoints of even-length axis-aligned regions.
    for index, end in enumerate((along.min(), along.max())):
        if abs(end - round(end)) == 0.5:
            corners[index * 2 : index * 2 + 2] += (end - round(end)) * axes[:, 1]
    return (
        cv.fillConvexPoly(np.zeros(mask.shape, "B"), np.rint(corners).astype("i"), 1)
        > 0
    )


def cut(im, mask, radius):
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    margin = radius + 5
    region = np.s_[
        max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin
    ]
    local = mask[region]
    dist = cv.distanceTransform(
        local.astype("B"), cv.DIST_L2, 5
    ) - cv.distanceTransform((~local).astype("B"), cv.DIST_L2, 5)
    labels = np.where(
        dist > min(radius, dist.max() * 0.8),
        cv.GC_FGD,
        np.where(
            dist > 0, cv.GC_PR_FGD, np.where(dist >= -radius, cv.GC_PR_BGD, cv.GC_BGD)
        ),
    ).astype("B")
    if not (labels == cv.GC_BGD).any() or not (labels == cv.GC_FGD).any():
        return None
    cv.setRNGSeed(42)
    cv.grabCut(im[region], labels, None, None, None, 3, cv.GC_INIT_WITH_MASK)
    out = np.zeros_like(mask)
    out[region] = labels % 2
    return out


def predict(im, mask, unit):
    if not mask.any() or mask.all():
        return None, None
    straight = strip(im, mask)
    if straight is not None:
        return straight, straight
    narrow = cut(im, mask, max(1, round(unit / 6)))
    wide = cut(im, mask, max(2, round(unit / 2)))
    if narrow is None or wide is None:
        return None, None
    agree = (narrow & wide).sum() * 3 > 2 * (narrow | wide).sum()
    return wide, wide if agree else None


def inspect(paths, areas, outlines, unit):
    for i, (path, area) in enumerate(zip(paths, areas, strict=True)):
        mask = outlines.get(i)
        if mask is None or mask.sum() != area:
            yield None, None
        else:
            yield predict(read(path), mask, unit)
