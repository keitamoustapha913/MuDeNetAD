"""Recheck ambiguous endpoints after hiding competing compact components."""

import cv2 as cv
import numpy as np

from . import extent_dense as dense
from . import site_profile_completion as profiles


def remeasure(image, record, points, cutoff, radius, detector, expected):
    """Replace only an intermediate length whose tip lies inside another part."""
    if not points[-1, 2] <= cutoff < points[-2, 2]:
        return None
    scores, ends, grids = record
    tolerance = np.ptp(expected) / 6
    between = (ends[:2] > expected[0] + tolerance) & (
        ends[:2] < expected[1] - tolerance
    )
    if between.sum() != 1:
        return None
    k = int(between.argmax())
    grid = grids[k]
    # Compact detections live on a 256 by 192 grid.
    ratio = np.array(image.shape[1::-1]) / [256, 192]
    centers = (points[:-1, :2] + 0.5) * ratio - 0.5
    distance = np.linalg.norm((grid[..., None, :] - centers) / ratio, axis=-1).min(-1)
    if ends[k] >= grid.shape[1] or distance[24, ends[k]] >= radius:
        return None
    strip = cv.remap(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), grid.astype("f"), None, cv.INTER_LINEAR
    )
    strip[distance < radius] = np.median(strip)
    end = dense.measure(detector[2], strip[None])[0]
    if end <= 5 or end > expected[0] + tolerance:
        return None
    updated = ends.copy()
    updated[k] = end
    return scores, updated, grids


def reconsider(detector, pairs, validation, records, images, result, net, shape):
    """Use a masked observation to resolve a split vote or revise its outline."""
    points, cutoff, radius, _, _ = result
    spans = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
    expected = np.median(spans, axis=0) / detector[3] * 10 - 1.5
    selected = {}
    for i, (image, record, pts) in enumerate(
        zip(images, records, points[2], strict=True)
    ):
        revised = remeasure(image, record, pts, cutoff, radius, detector, expected)
        if revised is not None:
            selected[i] = revised
    if not selected:
        return {}
    proposals = profiles.masks(
        detector, pairs, validation, list(selected.values()), net, shape
    )
    revisions = {}
    for i, options in zip(selected, proposals, strict=True):
        if options is None or not options[1].any():
            continue
        revisions[i] = options[1]
    return revisions
