"""Look for coherent edges outside the inventory predicted by the part networks."""

from itertools import pairwise

import cv2 as cv
import numpy as np


def residual(gray, inside, compact, points, angles, lengths, radius):
    region = inside.astype("B")
    for x, y in compact:
        cv.circle(region, (round(x), round(y)), 2 * radius, 0, -1)
    for pt, theta, length in zip(points, angles, lengths, strict=True):
        angle = np.deg2rad(theta)
        u = np.array([np.cos(angle), np.sin(angle)])
        cv.line(
            region,
            tuple(pt.astype(int)),
            tuple((pt + u * (length * 2)).astype(int)),
            0,
            round(radius * 3.15),
        )
        cv.circle(region, tuple(pt.astype(int)), round(radius * 1.85), 0, -1)
    detail = cv.absdiff(gray, cv.GaussianBlur(gray, (0, 0), radius / 7))
    return (detail > 10) & (region > 0)


def clusters(mask, kernel):
    n, labels, stats, _ = cv.connectedComponentsWithStats(
        cv.dilate(mask.astype("B"), kernel)
    )
    counts = np.bincount(labels[mask], minlength=n)
    scores = counts[1:] ** 2 / stats[1:, 4]
    order = np.argsort(-scores)[:2]
    return scores[order], labels, order + 1


def terminal(mask, filled, radius):
    """Estimate a damaged end from the measured width along a residual component."""
    y, x = np.where(mask)
    if len(x) < 2:
        return None
    xy = np.c_[x, y]
    center = xy.mean(0)
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    normal = np.array([-axis[1], axis[0]])
    pos = (xy - center) @ axis
    across = (xy - center) @ normal
    if np.ptp(pos) < 2 * np.ptp(across):
        return None
    bins = np.linspace(pos.min(), pos.max(), 8)
    widths = []
    for lo, hi in pairwise(bins):
        section = across[(pos >= lo) & (pos <= hi)]
        if len(section) < 2:
            return None
        widths.append(np.ptp(section))
    ends = [max(widths[:2]), max(widths[-2:])]
    if ends[0] == ends[1]:
        return None
    direction = 2 * int(np.argmax(ends)) - 1
    tip = (pos * direction).max()
    if max(ends) > np.median(widths) * 1.3:
        # A broad end remains visible. Keep only the material near that end.
        yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
        distance = ((xx - center[0]) * axis[0] + (yy - center[1]) * axis[1]) * direction
        # Include boundary pixels despite roundoff in the fitted axis.
        return filled & (distance >= tip - 3 * radius - 1e-9)
    # A thin shaft with no wider end suggests a missing terminal.
    c = center + direction * (tip + radius) * axis
    half = round(radius * 1.15)
    wide = round(radius * 1.65)
    corners = np.array([[-half, -wide], [-half, wide], [half, wide], [half, -wide]])
    polygon = c + corners @ np.stack([axis, normal])
    return (
        cv.fillConvexPoly(np.zeros_like(mask, "B"), polygon.round().astype("i"), 1) > 0
    )


def outlines(mask, scores, labels, ids, kernel, radius, weak):
    keep = ids[scores > scores[0] / 2]
    broad = np.isin(labels, keep)
    pixels = broad & mask
    tight = cv.morphologyEx(pixels.astype("B"), cv.MORPH_CLOSE, kernel) > 0
    single = terminal(pixels, tight, radius) if weak and len(keep) == 1 else None
    return {
        "broad": broad,
        "closed": tight,
        "adaptive": single
        if single is not None
        else (broad if len(keep) > 1 else tight),
    }


def compare(images, area, compact, rows, angles, lengths, radius, held, prior):
    inside = cv.distanceTransform(area.astype("B"), cv.DIST_L2, 5) > 2 * radius
    kernel = np.ones((2 * (radius // 4) + 1,) * 2, "B")
    limit = 0.0
    results = {name: list(prior) for name in ["broad", "closed", "adaptive"]}
    for i, (gray, pts, row, theta, widths) in enumerate(
        zip(images, compact, rows, angles, lengths, strict=True)
    ):
        if not np.isfinite(row).all() or (i >= held and prior[i - held].any()):
            continue
        mask = residual(gray, inside, pts, row[:2, 3:5] * 2, theta, widths, radius)
        scores, labels, ids = clusters(mask, kernel)
        if i < held:
            limit = max(limit, scores.sum())
        elif scores.sum() > limit:
            weak = row[1, 0] <= 0 or widths.min() < 1.5 * radius
            for name, m in outlines(
                mask, scores, labels, ids, kernel, radius, weak
            ).items():
                results[name][i - held] = m
    return results
