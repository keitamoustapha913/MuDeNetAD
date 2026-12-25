"""Estimate a moving material boundary from appearance changes between variants."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .conflict_pixels import ordered
from .context_views import observe
from .data import silhouette


def profile(image, points, axis, radius):
    center = round(points[:, 1 - axis].mean())
    view = image if axis else image.transpose(1, 0, 2)
    return view[:, max(0, center - radius // 3) : center + radius // 3].mean(1), center


def strongest(means, centers, radius):
    # Exclude changes close to the components used for registration.
    spread = means.std(0).mean(1)
    window = max(2, round(radius / 8))
    if len(spread) < 4 * radius + 1:
        return None
    diff = (
        np.convolve(spread, np.r_[np.ones(window), -np.ones(window)], mode="valid")
        / window
    )
    pos = np.arange(len(diff)) + window
    valid = (
        (abs(pos[:, None] - centers).min(1) > 1.5 * radius)
        & (pos >= 2 * radius)
        & (pos + 2 * radius <= len(spread))
    )
    if not valid.any() or not abs(diff[valid]).max() > 0:
        return None
    return int(pos[(abs(diff) * valid).argmax()])


def crossing(colors, before, after):
    """Minimize the summed assignment error on the two sides of a single cut."""
    direction = after - before
    values = (colors - before) @ direction / max(1e-8, direction @ direction)
    return int(np.argmin(np.r_[0, (values.clip(0, 1) - 0.5).cumsum()]))


@dataclass
class ContextBoundary:
    axis: int
    position: int
    radius: int
    before: np.ndarray
    after: np.ndarray
    anchor: int
    tolerance: int
    width: np.ndarray

    def cut(self, values, kind):
        start = self.position - 2 * self.radius
        segment = values[start : self.position + 2 * self.radius]
        return start + crossing(segment, self.before[kind], self.after[kind])

    @classmethod
    def learn(cls, model, train, val, rows):
        field = model.field
        axis = int(np.argmax(np.ptp(field.centers, axis=0)))
        radius = field.radius
        if radius < 6:
            return None

        def observations(images, group):
            for image, row in zip(images, rows[group], strict=True):
                pts = ordered(field.centers, row[:-1, :2])
                values, center = profile(image, pts, axis, radius)
                hist = observe(image, pts, radius)[1]
                kind = cdist(hist[None], field.modes).argmin()
                yield values, kind, center

        data = list(observations(train, "train"))
        x, k, _ = map(np.stack, zip(*data))
        if len(np.unique(k)) != len(field.modes):
            return None
        means = np.stack([x[k == i].mean(0) for i in range(len(field.modes))])
        pos = strongest(means, field.centers[:, axis], radius)
        if pos is None:
            return None
        a, b = radius // 2, radius // 6
        before = means[:, pos - a : pos - b].mean(1)
        after = means[:, pos + b : pos + a].mean(1)
        widths = []
        for image, (_, _, center) in zip(train[::4], data[::4], strict=True):
            support = silhouette(image) > 0.5
            if not axis:
                support = support.T
            dist = np.arange(support.shape[1]) - center
            widths.append(
                np.maximum(0, (dist * support).max(1) - (dist * support).min(1)) / 2
            )
        width = np.median(widths, 0)
        boundary = cls(axis, pos, radius, before, after, 0, 0, width)
        cuts = np.array(
            [boundary.cut(v, j) for v, j, _ in data + list(observations(val, "val"))]
        )
        boundary.anchor = int(np.median(cuts))
        boundary.tolerance = int(np.ptp(cuts))
        if boundary.tolerance >= radius or width[boundary.anchor] < 1:
            return None
        return boundary

    def proposals(self, model, pattern, image, row):
        if (row[:-1, 2] < pattern.visibility).any():
            return {}
        field = model.field
        pts = ordered(field.centers, row[:-1, :2])
        values, center = profile(image, pts, self.axis, self.radius)
        hist = observe(image, pts, self.radius)[1]
        kind = cdist(hist[None], field.modes).argmin()
        cut = self.cut(values, kind)
        if (
            abs(cut - self.anchor) <= self.tolerance
            or abs(cut - self.position) >= 2 * self.radius
        ):
            return {}
        lo, hi = sorted([cut, self.anchor])
        y, x = np.ogrid[: image.shape[0], : image.shape[1]]
        long, short = (y, x) if self.axis else (x, y)
        strip = (long >= lo) & (long < hi)
        distance = abs(short - center)
        fixed = strip & (distance <= self.width[self.anchor])
        adapted = strip & (distance <= self.width[long])
        result = {"unrestricted_band": adapted}
        deviation = cdist(hist[None], model.context.observations).min()
        if deviation <= 2 * model.context.limit:
            result.update(fixed_band=fixed, band=adapted)
        return result
