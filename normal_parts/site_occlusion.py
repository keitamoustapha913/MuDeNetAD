"""Separate a short part's endpoint from an adjacent compact component."""

import cv2 as cv
import numpy as np

from . import extent_dense, site_mobile_material
from .extent_sets import modes, proposals
from .paired_extent import adjust
from .site_redirect import aligned_pair


def margin(span, train):
    """Typical anchor error relative to independently extracted training contours."""
    sizes = modes([proposals(im) for im in train[::8]])
    if len(sizes) != 2:
        return 0
    errors = []
    for image in train[::3]:
        pair = extent_dense.teachers(image, sizes)
        if pair is None:
            continue
        delta = pair[:, 1] - pair[:, 0]
        unit = delta / np.linalg.norm(delta, axis=1)[:, None]
        anchors = pair[:, 0] + 0.65 * span.dense[3] * unit
        detected = span.dense[0].candidates(image, 5)[0][:2, :2]
        errors.extend(np.linalg.norm(anchors[:, None] - detected, axis=-1).min(1))
    return min(round(np.median(errors)), round(span.dense[3])) if errors else 0


def centers(compact, image):
    raw = site_mobile_material.scan(image, compact.pattern)
    x = site_mobile_material.crops([image], [raw], compact.pattern)
    rows = site_mobile_material.rescore(compact.detector, x, [raw])[0]
    return rows[rows[:, 0] > compact.population.cutoff, 1:]


def rotate(points, width):
    return np.column_stack([points[:, 1], width - 1 - points[:, 0]])


def locate(span, pair, points, radius, shape, *, hide=True, refine=True):
    views, axes, _ = pair
    expected, tolerance, _ = span.limits
    short, long = expected
    # Ask whether the expected tip would run into another detected object.
    tips = axes[:, 24, short]
    distances = np.linalg.norm(tips[:, None] - points, axis=-1)
    if distances.min() > radius:
        return None
    ends = extent_dense.measure(span.dense[2], views)
    if hide:
        cleared = views.copy()
        fill = np.median(views)
        for point in points:
            cleared[np.sum((axes - point) ** 2, axis=-1) <= radius**2] = fill
        alternate = extent_dense.measure(span.dense[2], cleared)
        ends = np.where(ends < short - tolerance, ends, alternate)
    i = ends.argmin()
    if ends[i] >= short - tolerance or abs(ends[1 - i] - long) > tolerance:
        return None
    if distances[i].min() > radius:
        return None
    if refine:
        axes = adjust(views, axes, ends)
    mask = extent_dense.outline(
        shape, (None, ends, axes), span.limits, span.dense[-1], extra=False
    )
    return int(distances[i].argmin()), mask


def review(image, mobile, prior, records, padding=0, *, hide=True, refine=True):
    span = mobile.span
    pop = mobile.compact.population
    radius = 2 * pop.radius
    if len(records) != 4 or prior.sum() > np.pi * radius**2:
        return prior
    if any(scores[2] > span.limits[2] for scores, _, _ in records):
        return prior
    points = centers(mobile.compact, image)
    if not len(points) or len(points) != pop.count:
        return prior
    if prior.any():
        pixels = np.column_stack(np.where(prior))[:, ::-1]
        near = np.linalg.norm(pixels[:, None] - points, axis=-1) <= radius
        if near.sum(0).max() <= len(pixels) / 2:
            return prior
    regions = {}
    for turn, record in enumerate(records):
        rotated = np.rot90(image, turn)
        pair = aligned_pair(rotated, span, record)
        if pair is not None:
            result = locate(
                span, pair, points, radius, rotated.shape[:2], hide=hide, refine=refine
            )
            if result is not None:
                index, mask = result
                regions.setdefault(index, []).append(np.rot90(mask, -turn))
        points = rotate(points, rotated.shape[1])
    for votes in regions.values():
        if len(votes) >= 3:
            mask = np.sum(votes, axis=0) >= 2
            if mask.any() and not (mask & prior).any():
                if padding:
                    kernel = cv.getStructuringElement(
                        cv.MORPH_ELLIPSE, (2 * padding + 1,) * 2
                    )
                    mask = cv.dilate(mask.astype("B"), kernel) > 0
                return mask
    return prior
