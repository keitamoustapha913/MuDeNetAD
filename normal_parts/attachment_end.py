"""Recover a weak landmark from the two ends of a learned attachment."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .mobile_texture import features


def segments(image, net, radius):
    """Propose axes from connected regions of neural attachment support."""
    data, grad = features(image)
    mask = cv.resize(net.raw(data), grad.shape[::-1]) > 0
    contours, _ = cv.findContours(
        mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
    )
    for contour in contours:
        center, (w, h), angle = cv.minAreaRect(contour)
        if not 0.4 * radius <= min(w, h) <= 2 * radius or max(w, h) < 3.25 * radius:
            continue
        theta = np.deg2rad(angle + (90 if h > w else 0))
        v = np.array([np.cos(theta), np.sin(theta)]) * max(w, h) / 2
        yield center - v, center + v


def sample(gray, origin, axis, x, y):
    side = axis[::-1] * [1, -1]
    grid = origin + axis * x[None, :, None] + side * y[:, None, None]
    return cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR)


def refine(gray, p, q, scale):
    """Fit the bright centerline and find the steepest rise at each end."""
    length = np.linalg.norm(q - p)
    axis = (q - p) / length
    side = axis[::-1] * [1, -1]
    x = np.arange(12, length / scale - 12) * scale
    y = np.arange(-16, 17) * scale
    z = sample(gray, p, axis, x, y).astype("f")
    weights = (z - np.percentile(z, 20, axis=0) - 25).clip(0, 120)
    centers = (weights * y[:, None]).sum(0) / weights.sum(0).clip(1)
    line = np.polyfit(x, centers, 1)
    p = p + side * line[1]
    q = q + side * np.polyval(line, length)
    axis = (q - p) / np.linalg.norm(q - p)

    def endpoint(point, direction):
        strip = sample(
            gray, point, direction, np.arange(-25, 25) * scale, np.arange(-6, 7) * scale
        )
        profile = np.convolve(np.median(strip, 0), np.ones(4) / 4, "same")
        offset = np.argmax(profile[4:] - profile[:-4]) + 2 - 25
        return point + direction * offset * scale

    return endpoint(p, axis), endpoint(q, -axis)


def evidence(gray, p, q, scale):
    """Measure peak terminal brightness, neighboring material and visible width."""
    axis = (q - p) / np.linalg.norm(q - p)
    view = sample(gray, p, axis, np.arange(-28, 60) * scale, np.arange(-18, 19) * scale)
    peak = cv.blur(view[:, :50].astype("f"), (16, 30))[15:-15, 8:-8].max()
    level = view[8:29, 38:].mean()
    width = (view[4:33, 28:34] > 110).mean()
    return peak, level, width


def measurements(gray, a, b, radius):
    scale = radius / 20
    p, q = refine(gray, a, b, scale)
    left = evidence(gray, p, q, scale)
    right = evidence(gray, q, p, scale)
    contrast = max(left[0], right[0]) / max(1, left[1], right[1])
    return p, q, contrast, left[2], right[2]


def footprint(views):
    """Estimate the extent of the wider terminal region in aligned normal views."""
    typical = np.median(views, axis=0)
    _, mask = cv.threshold(typical.astype("uint8"), 0, 1, cv.THRESH_OTSU)
    if not mask.any():
        return None
    widths = mask.sum(0)
    height = np.median(widths[36:45])
    if height <= 0:
        return None
    occupied = np.flatnonzero(widths >= height * 0.75)
    groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > 1) + 1)
    group = next((g for g in groups if 40 in g), None)
    if group is None or group[0] == 0 or group[-1] == len(widths) - 1:
        return None
    # Use the same one-sixth margin per side as the paired extent detector.
    return (len(group) / 15, float(height) / 15)


def project(shape, p, q, radius, size):
    length, width = size
    half = width / 2
    axis = (q - p) / np.linalg.norm(q - p)
    side = axis[::-1] * [1, -1]
    corners = [
        p + radius * (axis * x + side * y)
        for x, y in [(0, -half), (0, half), (-length, half), (-length, -half)]
    ]
    mask = np.zeros(shape, "uint8")
    cv.fillConvexPoly(mask, np.rint(corners).astype("int32"), 1)
    return mask > 0


@dataclass
class AttachmentEnd:
    contrast: float
    direction: int
    agreement: float
    size: tuple
    min_width: float

    @classmethod
    def learn(cls, inventory, net, validation):
        radius = inventory.radius
        ratios = []
        differences = []
        views = []
        widths = []
        for image in validation:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            points, _ = inventory.model.locate(image)
            for a, b in segments(image, net, radius):
                distances = np.linalg.norm(
                    points[:2, None, :2] - np.stack([a, b]), axis=2
                ).min(0)
                if min(distances) > 1.4 * radius:
                    continue
                _, _, ratio, left, right = measurements(gray, a, b, radius)
                ratios.append(ratio)
                widths.append(max(left, right))
                axis = (b - a) / np.linalg.norm(b - a)
                if distances[1] < distances[0]:
                    axis = -axis
                start = a if distances[0] < distances[1] else b
                center = points[
                    np.linalg.norm(points[:2, :2] - start, axis=1).argmin(), :2
                ]
                offsets = np.arange(-40, 41) * radius / 20
                views.append(sample(gray, center, axis, offsets, offsets))
                differences.append(
                    (left - right) * (1 if distances[0] < distances[1] else -1)
                )
        if len(ratios) < 16:
            return None
        signs = np.sign(differences)
        direction = int(np.sign(signs.sum()))
        agreement = float(np.mean(signs == direction))
        if not direction or agreement < 0.75:
            return None
        size = footprint(views)
        if size is None:
            return None
        return cls(
            float(min(ratios)), direction, agreement, size, float(min(widths)) / 2
        )

    def predict(self, image, net, points, radius):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        candidates = []
        for a, b in segments(image, net, radius):
            if (
                min(
                    np.linalg.norm(a - points[0, :2]), np.linalg.norm(b - points[0, :2])
                )
                < 1.75 * radius
            ):
                continue
            p, q, ratio, left, right = measurements(gray, a, b, radius)
            if (
                ratio >= self.contrast
                or left == right
                or max(left, right) < self.min_width
            ):
                continue
            if (left - right) * self.direction < 0:
                p, q = q, p
            candidates.append((ratio, p, q))
        if not candidates:
            return None
        _, p, q = min(candidates, key=lambda row: row[0])
        return project(gray.shape, p, q, radius, self.size)
