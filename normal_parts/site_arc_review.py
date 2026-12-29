"""Revisit small warnings that extend outside the learned ring of a compact part."""

import numpy as np

from .site_arc_gap import measures, outline, polar
from .site_partial_component import candidates


def target(prior, points, radii):
    y, x = np.where(prior)
    if not len(x) or not len(points):
        return None
    inner, outer = radii
    # Allow for uncertainty in the center and the soft inner and outer edges.
    band = (0.8 * inner, 1.1 * outer)
    if max(np.ptp(x), np.ptp(y)) > 3 * outer:
        return None
    distances = np.linalg.norm(points - [x.mean(), y.mean()], axis=1)
    j = distances.argmin()
    if distances[j] > band[1]:
        return None
    point = points[j]
    radius = np.hypot(x - point[0], y - point[1])
    if ((radius >= band[0]) & (radius <= band[1])).mean() >= 0.75:
        return None
    return point, band


def review(model, arc, image, prior, method):
    if not prior.any() or prior.sum() > np.pi * (1.1 * arc.radii[1]) ** 2:
        return prior
    rows, _ = candidates(model, [image])
    part = target(prior, rows[0, : model.population.count, 1:], arc.radii)
    if part is None:
        return prior
    point, band = part
    samples = polar(image, point[None], len(model.pattern))
    logits, values = measures(arc.net, samples[None])
    index = {"neural": 0, "direct": 1, "joint": 2}[method]
    if values[0, 0, index] <= arc.limits[index]:
        return prior
    mask = outline(prior.shape, point, logits[0, 0], band)
    return mask if mask.any() else prior
