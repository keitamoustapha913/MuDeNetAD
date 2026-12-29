"""Look for spare copies of the learned compact template at unexpected scales."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_radial_review as radial
from . import site_template_completion as template
from .site_template_gaps import locate


@dataclass
class ScaleSearch:
    pattern: np.ndarray
    native: np.ndarray
    boundary: np.ndarray
    unit: int
    count: int

    def scan(self, image):
        points = locate(image, self.pattern, self.count)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        peaks = radial.scale_search(
            gray, points[:-1], self.native, self.boundary, self.unit
        )
        return gray, points, peaks


def fit(images, validation, *, group):
    if not len(images) or not len(validation):
        return None
    pattern = template.template(group, images)
    if pattern is None:
        return None
    radius = len(pattern) // 2
    shape = images[0].shape[:2]
    width = round(radius * shape[1] / 256)
    unit = round(radius * np.mean(np.array(shape[::-1]) / [256, 192]))
    if unit < 4 or width < 1:
        return None
    points = np.stack([template.locate(im, pattern, group.count) for im in images])
    boundary = template.enclosure(points, radius, shape)
    native = cv.resize(cv.cvtColor(pattern, cv.COLOR_BGR2GRAY), (2 * width + 1,) * 2)
    search = ScaleSearch(pattern, native, boundary, unit, group.count)
    validation_rows = [search.scan(im) for im in validation]
    cutoff = template.cutoff(np.stack([p[:, [1, 2, 0]] for _, p, _ in validation_rows]))
    if cutoff is None:
        return None
    # Include training extremes. A reflection can be stronger than every
    # validation candidate, especially with few validation photographs.
    peaks = [row[2] for row in validation_rows]
    peaks.extend(search.scan(im)[2] for im in images)
    if not len(peaks[0]):
        return None
    candidates = np.stack(peaks)
    model = (search, cutoff, candidates[:, :, 0].max(0), candidates[:, :, 1].max())
    return model, model


def propose(model, image, previous_area):
    if previous_area:
        return None
    search, cutoff, appearance, agreement = model
    gray, points, peaks = search.scan(image)
    if points[-2, 0] <= cutoff or points[-1, 0] > cutoff:
        return None
    good = (peaks[:, 0] > appearance) & (peaks[:, 1] > agreement)
    if not good.any():
        return None
    _, _, x, y, r = peaks[np.where(good, peaks[:, 0], -1).argmax()]
    # Sample past the original crop so both edges of the band are visible.
    outer = r + 2 * max(1, round(search.unit / 7))
    profile = radial.radial(gray, x, y, outer).mean(1)
    return radial.band(gray.shape, x, y, outer, profile, adaptive=True)
