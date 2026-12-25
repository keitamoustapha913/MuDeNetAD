"""Estimate which support boundaries could change with the attachment held fixed."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .material_span import Span
from .span_links import features


def limits(profile):
    """Use the bright or dark interval containing the landmark."""
    z = np.uint8(np.rint(profile))
    _, labels = cv.threshold(z, 0, 1, cv.THRESH_BINARY | cv.THRESH_OTSU)
    labels = labels.ravel()
    mid = len(z) // 2
    outside = np.flatnonzero(labels != labels[mid])
    if not np.any(outside < mid) or not np.any(outside > mid):
        return None
    return int(outside[outside < mid].max() + 1 - mid), int(
        outside[outside > mid].min() - mid
    )


def differences(current, other, offset, other_offset, margin, *, exchange):
    delta = other - current
    shift = np.clip(offset - other_offset, -abs(delta) / 2, abs(delta) / 2)
    if exchange:
        return delta / 2 + shift * np.array([-1, 1])
    if delta >= 0:
        return np.full(2, delta)
    distances = current / 2 + offset * np.array([1, -1]) - margin
    return -np.minimum(-delta, np.maximum(0, distances))


@dataclass
class Repairs:
    extent: tuple
    tolerance: float
    margin: float

    @classmethod
    def learn(cls, links, images, rows):
        span = links.span
        views = []
        radius = span.half
        v, u = np.mgrid[-radius // 8 : radius // 8 + 1, -radius : radius + 1]
        for im, row in zip(images, rows, strict=True):
            frame = Span.locate(span.centers, row[:-1, :2], radius)
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            for i in range(2):
                axis = (1 - 2 * i) * frame.axis / np.linalg.norm(frame.axis)
                grid = (
                    frame.origin
                    + i * frame.axis
                    + v[..., None] * frame.normal
                    + u[..., None] * axis
                )
                views.append(cv.remap(gray, np.float32(grid), None, cv.INTER_NEAREST))
        extent = limits(np.median(np.stack(views), axis=(0, 1)))
        if extent is None:
            return None
        sizes, offsets = features(links.views, links.position).transpose(2, 0, 1)
        tolerance = float(np.abs(sizes[:, 0] - sizes[:, 1]).max())
        margin = float(np.quantile(sizes / 2 - np.abs(offsets), 0.05))
        return cls(extent, tolerance, max(margin, 0.0))

    def predict(self, links, frame, ends, image, mask, expected):
        lo, hi = links.span.bounds
        observed = mask.copy()
        observed[:, :lo] = False
        observed[:, hi:] = False
        result = frame.project(image.shape[:2], observed)
        sizes, offsets = features(ends, links.position).T
        exchange = abs(sizes[0] - sizes[1]) > self.tolerance
        for i in range(2):
            axis = (1 - 2 * i) * frame.axis / np.linalg.norm(frame.axis)
            center = (
                frame.origin + i * frame.axis + (ends[i, 1] - frame.half) * frame.normal
            )
            alternative = sizes[1 - i] if exchange else expected[i]
            changes = differences(
                sizes[i],
                alternative,
                offsets[i],
                offsets[1 - i],
                self.margin,
                exchange=exchange,
            )
            low, high = self.extent
            for sign, d in zip((-1, 1), changes, strict=True):
                if abs(d) < 1:
                    continue
                a = center + sign * sizes[i] / 2 * frame.normal
                b = a + sign * d * frame.normal
                points = [
                    a + low * axis,
                    a + high * axis,
                    b + high * axis,
                    b + low * axis,
                ]
                cv.fillConvexPoly(
                    result.view(np.uint8), np.rint(points).astype(np.int32), 1
                )
        return result
