"""Find unusually long aligned edges and recover the material around them."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_aperture as previous
from .shared_lengths import Inspector as LengthInspector


@dataclass
class Segment:
    length: float
    center: np.ndarray
    axis: np.ndarray


@dataclass
class Strip:
    overlap: float
    gap: float
    length: float
    center: np.ndarray
    axes: np.ndarray


def parallel(segments, width):
    """Measure common span along the longer edge. Opposite gradients bracket a strip."""
    rows = sorted(segments, key=lambda edge: -edge.length)
    for j, line in enumerate(rows):
        axis = line.axis
        normal = np.array([-axis[1], axis[0]])
        for other in rows[j + 1 :]:
            if axis @ other.axis > -0.999:
                continue
            delta = other.center - line.center
            across = delta @ normal
            if not 2 <= abs(across) <= width:
                continue
            shift = delta @ axis
            a, b = line.length / 2, other.length / 2
            overlap = min(a, shift + b) - max(-a, shift - b)
            if overlap > 0:
                yield Strip(
                    float(overlap),
                    float(abs(across)),
                    line.length,
                    line.center + normal * across / 2,
                    np.stack([axis, normal]),
                )


def strips(gray, depth, width):
    lines = cv.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return []
    segments = []
    for a, b in lines.reshape(-1, 2, 2):
        length = np.linalg.norm(b - a)
        if length < 1.8 * width:
            continue
        center = (a + b) / 2
        x, y = center.astype(int)
        if depth[y, x] > width:
            segments.append(Segment(float(length), center, (b - a) / length))
    return list(parallel(segments, width))


def strongest(gray, depth, width):
    return max(strips(gray, depth, width), key=lambda row: row.overlap, default=None)


def profiles(gray, strip, width):
    half = round(strip.length / 2) + 2 * width
    x = np.arange(-half, half + 1)
    y = np.arange(-width, width + 1)
    axis, normal = strip.axes
    coords = strip.center + y[:, None, None] * normal + x[:, None] * axis
    field = cv.remap(gray, coords.astype("f"), None, cv.INTER_LINEAR).astype("f")
    mid = abs(x) < strip.length * 0.4
    typical = np.median(field[:, mid], axis=1)
    sides = []
    for side in (typical[width::-1], typical[width:]):
        side = side[: round(width * 0.65)]
        sides.append(int(np.argmax(side <= np.quantile(side, 0.15) + 3)))
    bright = field[width - 2 : width + 3].mean(0)
    ends = []
    for sign in (-1, 1):
        along = x * sign
        stop = (along > strip.length / 2) & (bright < np.median(bright[mid]) * 0.55)
        ends.append(int(along[stop].min(initial=half)) + 1)
    return sides, ends


def paint(shape, strip, sides, ends):
    left, right = ends
    low, high = sides
    box = np.array([[-left, -low], [right, -low], [right, high], [-left, high]])
    xy = box @ strip.axes + strip.center
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(xy).astype("i"), 1) > 0


@dataclass
class Rails:
    depth: np.ndarray
    width: int
    limit: float

    @classmethod
    def learn(cls, aperture, lengths, images, valid):
        if aperture is None or lengths is None or lengths.width < 5 or not len(valid):
            return None
        depth = cv.distanceTransform(aperture.region.astype("B"), cv.DIST_L2, 5)

        def spans(data):
            for im in data:
                row = strongest(
                    cv.cvtColor(im, cv.COLOR_BGR2GRAY), depth, lengths.width
                )
                if row is not None:
                    yield row.overlap

        train = list(spans(images))
        held = list(spans(valid))
        if not train or not held:
            return None
        return cls(depth, lengths.width, max(train + held) + 1)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "edges", "sides", "complete"), prior)
        if prior.any():
            return result
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        row = strongest(gray, self.depth, self.width)
        if row is None or row.overlap <= self.limit:
            return result
        sides, ends = profiles(gray, row, self.width)
        span = [row.length / 2] * 2
        result["edges"] = paint(prior.shape, row, [row.gap / 2] * 2, span)
        result["sides"] = paint(prior.shape, row, sides, span)
        result["complete"] = paint(prior.shape, row, sides, ends)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    rails: Rails | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, LengthInspector):
            layer = getattr(layer, "base", None)
        lengths = layer.lengths if layer else None
        return cls(base, Rails.learn(base.aperture, lengths, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.rails is None
            else self.rails.options(image, prior)["complete"]
        )
