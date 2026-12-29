"""Reconcile repeated views with the learned inventory of two distinct lengths."""

import cv2 as cv
import numpy as np


def distances(record):
    """Match both ends, allowing a profile to be detected in reverse."""
    grids = record[2][:3]
    starts = grids[:, 24, 5]
    ends = grids[np.arange(3), 24, record[1][:3].clip(0, grids.shape[2] - 1)]
    segments = np.stack((starts, ends), axis=1)
    return np.minimum.reduce(
        [
            np.linalg.norm(segments[:, None] - other, axis=-1).max(axis=2)
            for other in (segments, segments[:, ::-1])
        ]
    )


def project(shape, grid, pattern, scale):
    """Return a normal component outline in image coordinates."""
    out = np.zeros(shape, "B")
    for contour in cv.findContours(pattern, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        u, v = contour[:, 0].T
        cv.fillPoly(out, [np.int32(np.rint(grid[v, u]))], 1)
    margin = round(scale * 0.2)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    return cv.dilate(out, kernel) > 0


def review(
    record, expected, lengths, patterns, scale, threshold, third, mask, proposal
):
    """Abstain on uncertain identities or geometry. An empty mask clears an echo."""
    cost = abs(record[1][:2, None] - expected)
    if cost.min(1).max() > np.ptp(expected) / 4:
        return None
    distance = distances(record)
    if distance[0, 1] < scale * 1.5:
        return None
    pair = cost.argmin(1)
    weight, extra = proposal
    if weight <= threshold:
        if (
            pair[0] != pair[1]
            and record[0][2] > third
            and distance[2, :2].min() < scale
        ):
            return np.zeros_like(mask)
        return None
    if extra is None or not extra.any():
        return None
    # Residuals are measured in image pixels, unlike the sampled profile ends.
    xy = np.column_stack(np.where(extra)[::-1]).astype("f")
    width, length = sorted(cv.minAreaRect(xy)[1])
    error = abs(lengths - length)
    if (
        error.min() > np.ptp(lengths) / 4
        or not 1.5 * scale <= width <= 3.2 * scale
        or length < 2 * width
    ):
        return None
    kind = error.argmin()
    if pair[0] == pair[1] == kind:
        return None
    # Mark both copies of the overrepresented type, whichever was found first.
    repeated = pair[0] if pair[0] == pair[1] else kind
    out = extra.copy() if kind == repeated else np.zeros_like(extra)
    for k in np.flatnonzero(pair == repeated):
        out |= project(out.shape, record[2][k], patterns[repeated], scale)
    return out
