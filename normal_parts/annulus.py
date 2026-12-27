"""Learn whether surface details match a disjoint surrounding band."""

import cv2 as cv
import numpy as np

from .habitat import focused_examples
from .rind import field, fit, limits, project, proposals


def bands(im, sub, nested=False, *, stable=False):
    # Evaluate moments only on the four-pixel sampling lattice.
    y, x = np.where(sub)
    x, y = 4 * x + 24, 4 * y + 24
    c = cv.copyMakeBorder(im, 24, 24, 24, 24, cv.BORDER_REFLECT).astype("f")
    g = cv.cvtColor(c, cv.COLOR_BGR2GRAY)
    dx, dy = cv.Sobel(g, cv.CV_32F, 1, 0), cv.Sobel(g, cv.CV_32F, 0, 1)
    # Explicit operations avoid alignment-dependent rounding in the fused magnitude kernel.
    mag = np.sqrt(dx * dx + dy * dy) if stable else cv.magnitude(dx, dy)
    fine = np.abs(g - cv.blur(g, (5, 5)))
    planes = np.dstack((c, c * c, dx, dy, mag, fine, fine * fine))
    integral = cv.integral(planes, sdepth=cv.CV_64F)
    prev, size = 0, 0
    out = []
    for r in (4, 12, 24):
        total = (
            integral[y + r + 1, x + r + 1]
            - integral[y - r, x + r + 1]
            - integral[y + r + 1, x - r]
            + integral[y - r, x - r]
        )
        area = (2 * r + 1) ** 2
        a = ((total - prev) / (area - size)).astype("f")
        if not nested:
            prev, size = total, area
        color = a[:, :3]
        sd = np.sqrt(np.maximum(0, a[:, 3:6] - color**2))
        coherence = np.hypot(a[:, 6], a[:, 7]) / (1 + a[:, 8])
        out.extend(
            [
                color,
                sd,
                coherence,
                a[:, 8:10],
                np.sqrt(np.maximum(0, a[:, 10] - a[:, 9] ** 2)),
            ]
        )
    return np.column_stack(out)


def options(nets, rows, sub):
    f = np.zeros(sub.shape, "f")
    f[sub] = field(nets, rows[:, None, :]).ravel()
    return proposals(f, sub)


def outline(im, region):
    return project(np.ones(im.shape[:2], bool), region, 4)


def decision(values, cut, margin=1.0, confirmation=0.9):
    return values[2] > margin * cut[2] and (
        values[0] > confirmation * cut[0] or values[1] > confirmation * cut[1]
    )


def extent(values):
    peak, _, mass = values
    return mass / peak if peak > 0 else 0.0


def calibration(cal):
    return (*limits(cal), max(map(extent, cal)))


def spread(values, cut, margin=1.4):
    return values[2] > margin * cut[2] and extent(values) > margin * cut[3]


def training_rows(images, nested=False):
    _, sub, _, _ = focused_examples(images)
    rng = np.random.default_rng(42)
    rows = np.concatenate(
        [bands(im, sub, nested)[rng.integers(sub.sum(), size=512)] for im in images]
    )
    return rows, sub


def learn(images, validation, seeds):
    rows, sub = training_rows(images)
    nets = fit(rows, seeds, 20)
    cal = []
    for im in validation:
        opts = options(nets, bands(im, sub), sub)
        cal.append([v for v, _ in opts] or [0.0] * 3)
    return nets, sub, calibration(cal)


def predict(nets, sub, cut, im, prior, margin=1.4):
    if prior.any():
        return prior
    opts = options(nets, bands(im, sub), sub)
    if opts and spread([v for v, _ in opts], cut, margin):
        return outline(im, opts[2][1])
    return prior
