"""Estimate available space for missing components in a moving enclosure."""

import cv2 as cv
import numpy as np
import torch

from . import extent_dense
from . import site_enclosure as geometry
from . import site_joint_residue as residue
from .site_span_partner import repair

METHODS = (
    "duplicate",
    "registered",
    "templates",
    "neural_count",
    "confirmed",
    "partner",
    "calibrated",
)


def margins(frames, rows, model):
    """Project healthy detections into a common frame and trim extreme outliers."""
    k = model.population.count
    points = np.vstack(
        [
            (p[:k, 1:] - origin) @ axes.T / size
            for (origin, axes, size), p in zip(frames, rows, strict=True)
        ]
    )
    size = np.median([f[2] for f in frames], 0)
    near, far = np.quantile(points, [0.001, 0.999], axis=0)
    clearance = np.stack([near, 1 - far]) * size
    radius = len(model.pattern) // 2
    return np.where(clearance > 3 * radius, clearance - radius, 0)


@torch.no_grad()
def appearance(im, net):
    network, mean, std = net
    scores = (
        network((torch.from_numpy(residue.texture(im)) - mean) / std)
        .sigmoid()
        .numpy()[:, :, 0]
    )
    return cv.resize(scores, im.shape[1::-1])


def clearance(taken, scores, radius):
    """Measure how far high-confidence material extends past the template."""
    d = cv.distanceTransform((~taken).astype("B"), cv.DIST_C, 3)
    sample = d[(d > 0) & (d <= radius) & (scores > 0.95)]
    return float(np.median(sample)) if sample.size else 0.0


def evidence(model, im, points, field, scores):
    inner = cv.erode(field.astype("B"), np.ones((23, 23), "B")) > 0
    rest = inner.astype("B")
    for _, x, y in points[: model.population.count]:
        cv.circle(rest, (int(x), int(y)), len(model.pattern) // 2, 0, -1)
    return int((rest & (scores > 0.5)).sum()), geometry.amount(
        im, points, inner, model.population
    )


def free(field, taken, width):
    edge = round(width / 2)
    inner = cv.erode(field.astype("B"), np.ones((2 * edge + 1,) * 2, "B"))
    covered = cv.dilate(taken.astype("B"), np.ones((2 * width + 1,) * 2, "B"))
    return (inner > 0) & (covered == 0)


def proposals(model, span, field, row, points, record, values, limits, width):
    whole = row[2] == model.boundary.sum()
    weak = record[0][1] < 0 and values[0] < limits[0]
    if not whole and not weak:
        return {}
    taken = geometry.occupied(field.shape, model.population, points, record, span)
    available = field & ~taken
    result = {"neural_count": available}
    if whole:
        result.update(registered=field, templates=available)
    elif values[1] >= limits[1]:
        return result
    result.update(
        confirmed=available, partner=available, calibrated=free(field, taken, width)
    )
    expected, tolerance = span.limits[:2]
    if (
        record[0][1] >= span.weak
        and (np.sort(record[1][:2]) < expected - tolerance).all()
    ):
        mask = repair(record, span.limits, span.dense[-1], span.partner, field.shape)
        if mask.any():
            result.update(partner=mask, calibrated=mask)
    return result


def compare(model, span, net, images, groups, prior, truth):
    result = {name: list(prior) for name in METHODS}
    train, val, test = images
    t, v, p = groups
    frames = [geometry.frame(im) for im in train]
    if net is None or any(f is None for f in frames):
        return result
    sizes = np.stack([f[2] for f in frames])
    if (sizes.std(0) > 0.1 * sizes.mean(0)).any():
        return result
    typical = np.median(sizes, 0)
    margin = margins(frames, t, model)

    def region(im):
        f = geometry.frame(im)
        if f is None or (abs(f[2] / typical - 1) > 0.1).any():
            return None
        return geometry.enclosure(im.shape[:2], f, margin)

    values = []
    widths = []
    for im, points in zip(val, v, strict=True):
        field = region(im)
        if field is None:
            continue
        scores = appearance(im, net)
        record = extent_dense.observe(im, span.dense)
        taken = geometry.occupied(field.shape, model.population, points, record, span)
        widths.append(clearance(taken, scores, model.population.radius))
        values.append(evidence(model, im, points, field, scores))
    if not values:
        return result
    limits = np.min(values, 0)
    width = round(float(np.median(widths)))
    for i, (im, points, row, target) in enumerate(
        zip(test, p, prior, truth, strict=True)
    ):
        field = region(im)
        if field is None:
            continue
        measures = evidence(model, im, points, field, appearance(im, net))
        if row[2] != model.boundary.sum() and measures[0] >= limits[0]:
            continue
        record = extent_dense.observe(im, span.dense)
        for key, mask in proposals(
            model, span, field, row, points, record, measures, limits, width
        ).items():
            result[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result


def extend(previous, comparisons):
    return {
        s: comparisons.get(s, dict.fromkeys(METHODS, rows["duplicate"]))
        for s, rows in previous.items()
    }
