"""Verify disputed lengths against independent contours and the remaining texture."""

import cv2 as cv
import numpy as np

from . import extent_dense, extent_sets, site_span_review


def match(image, template, lengths, scale):
    """Match both orientations. A contour can start at either end of a part."""
    rows = extent_sets.proposals(image)
    segments = []
    evidence = []
    for length, ref in zip(lengths, template, strict=True):
        candidates = rows[abs(rows[:, 0] - length) < scale * 0.3]
        if not len(candidates):
            return None
        candidates = np.repeat(candidates, 2, axis=0)
        candidates[1::2, 4] += np.pi
        angles = candidates[:, 4]
        direction = np.stack([np.cos(angles), np.sin(angles)], 1)
        origin = candidates[:, 2:4] - direction * candidates[:, :1] / 2
        center = origin + direction * scale * 0.65
        views, _ = extent_dense.sample(
            image, center, scale, np.rad2deg(angles[:, None]), compact=False
        )
        stop = round(length / scale * 10 - 1.5)
        if not 10 <= stop <= ref.shape[1]:
            return None
        patch = views[:, 0, :, :stop].astype("f")
        patch -= patch.mean(1, keepdims=True)
        reference = ref[:, :stop] - ref[:, :stop].mean(0)
        score = (patch * reference).sum((1, 2)) / np.sqrt(
            (patch**2).sum((1, 2)) * (reference**2).sum() + 1
        )
        i = score.argmax()
        # A partial match can bridge empty space between two nearby parts.
        axis = views[i, 0, 19:30, 4 : stop - 3].mean(0)
        minimum = cv.blur(axis[None], (7, 1)).min()
        evidence.append((score[i], minimum))
        segments.append([origin[i], origin[i] + direction[i] * length])
    return np.array(segments), np.array(evidence)


def separate(segments, centers, scale):
    """Require one distinct predicted anchor per segment, in either order."""
    distances = np.linalg.norm(segments[:, :, None] - centers, axis=-1).min(1)
    return (
        min(distances.diagonal().max(), distances[::-1].diagonal().max()) <= 1.5 * scale
    )


def residual(image, points, segments, inner, scale, width):
    exclude = np.zeros(inner.shape, "B")
    centers = (points[:-1, :2] + 0.5) * image.shape[1::-1] / [256, 192] - 0.5
    for center in np.rint(centers).astype(int):
        cv.circle(exclude, tuple(center), round(1.08 * width), 1, -1)
    for start, end in np.rint(segments).astype(int):
        cv.line(exclude, tuple(start), tuple(end), 1, round(1.9 * scale))
    return site_span_review.texture_residual(image, exclude, inner)[0]


def fit(selected, pairs, model, val, validation, result):
    points, limit, radius, _, _ = result
    scale = model[3]
    lengths = np.median(np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2), axis=0)
    if len(lengths) != 2 or not len(val):
        return None
    template = np.median(site_span_review.aligned(selected, pairs, scale), 0).astype(
        "f"
    )
    width = max(1, round(radius * val.shape[2] / 256))
    support = site_span_review.enclosure(points[0], radius, val.shape[1:3])
    inner = cv.erode(support.astype("B"), np.ones((2 * width - 1,) * 2, "B")) > 0
    evidence = []
    leftover = []
    for im, pts in zip(val, points[1], strict=True):
        found = match(im, template, lengths, scale)
        if found is not None:
            segments, quality = found
            evidence.extend(quality)
            leftover.append(residual(im, pts, segments, inner, scale, width))
    if len(leftover) < len(val) / 2 or not leftover:
        return None
    minimum = np.percentile(evidence, 1, axis=0)
    maximum = np.percentile(leftover, 75)
    third = max(record[0][2] for record in validation)

    def verify(i, image, record):
        pts = points[2][i]
        if pts[-1, 2] > limit or record[0][2] > third:
            return False
        found = match(image, template, lengths, scale)
        if found is None:
            return False
        segments, quality = found
        if (quality < minimum).any() or not separate(
            segments, record[2][:2, 24, 5], scale
        ):
            return False
        return residual(image, pts, segments, inner, scale, width) <= maximum

    return verify
