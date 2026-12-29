"""Transfer the held-out set predictor to aligned object occupancy profiles."""

import cv2 as cv
import numpy as np
import torch

from . import extent_dense as dense
from . import site_set_completion as sets


def occupancy(ends, width):
    return (np.arange(width) < np.asarray(ends)[..., None]).astype("f")


@torch.no_grad()
def complete(training, observations, net):
    """Predict each strip's foreground without showing that strip to the model."""
    memory, (evidence, _, _) = sets.prepare(training)
    _, choices = memory.inputs(observations)
    weights = net(evidence).squeeze(-1).softmax(0)
    prediction = (choices * weights).sum(2).numpy()
    return (prediction * memory.scale + memory.mean).clip(0, 1)


def project(grid, changed, patterns, shape):
    """Take transverse support from normal silhouettes at each changed position."""
    out = np.zeros(shape, "B")
    support = np.logical_or.reduce(patterns)
    for coords, row in zip(grid, changed, strict=True):
        starts, stops = np.where(np.diff(np.r_[False, row, False]))[0].reshape(-1, 2).T
        for start, stop in zip(starts, stops, strict=True):
            heights = np.where(support[:, start:stop].any(1))[0]
            if not len(heights):
                heights = np.where(support[:, support.shape[1] // 2])[0]
            if not len(heights):
                continue
            top, bottom = heights[[0, -1]]
            end = min(stop, len(row) - 1)
            polygon = coords[[top, top, bottom, bottom], [start, end, end, start]]
            cv.fillConvexPoly(out, np.rint(polygon).astype("i"), 1)
    return out > 0


def changes(pairs, scale, records, net, width):
    """Compare local, transferred and direct inventory predictions."""
    spans = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
    positions = np.rint(5 + (spans / scale - 0.65) * 10)
    expected = np.median(positions, axis=0)
    train = occupancy(positions, width)
    observed = np.stack([r[1][:2] for r in records])
    current = occupancy(observed, width)
    nearest = np.abs(observed[..., None] - expected).argmin(2)
    local = occupancy(expected[nearest], width)
    predicted = complete(train, current, net)
    direct = np.clip(occupancy(expected, width).sum(0) - current[:, ::-1], 0, 1)
    return np.stack(
        [abs(current - target) > 0.5 for target in (local, predicted, direct)], axis=1
    )


def calibrate(clean, edited):
    """Maximize sensitivity minus false alarm rate on synthetic endpoint edits."""
    thresholds = np.arange(clean.shape[-1] + 1)

    def rate(d):
        return (d.sum(3).max(2)[:, :, None] > thresholds).mean(0)

    return (rate(edited) - rate(clean)).argmax(1)


def masks(model, pairs, validation, records, net, shape):
    _, _, _, scale, patterns = model
    n = len(validation)
    scores = np.stack([r[0] for r in validation])
    weak, extra = scores[:, 1].min(), scores[:, 2].max()
    width = patterns[0].shape[1]
    edits = []
    for i, (_, ends, _) in enumerate(validation):
        for k in (0, 1):
            for value in (ends[1 - k], round((i + 0.5) * width / n)):
                altered = ends[:2].copy()
                altered[k] = value
                edits.append((None, altered, None))
    d = changes(pairs, scale, validation + edits + records, net, width)
    limit = calibrate(d[:n], d[n : n + len(edits)])
    diff = d[n + len(edits) :]
    limits = dense.calibrate(validation)
    for record, changeset in zip(records, diff, strict=True):
        confidence, _, grid = record
        if confidence[1] < weak:
            yield None
        elif confidence[2] > extra:
            yield [dense.outline(shape, record, limits, patterns)] * 3
        else:
            active = changeset.sum(2) > limit[:, None]
            yield [
                project(grid[:2], row, patterns, shape)
                for row in (changeset & active[:, :, None])
            ]


def fit(images, sizes, seed, *, with_indices=False):
    if len(sizes) != 2:
        return None
    samples = [
        (i, im, p)
        for i, im in enumerate(images)
        if (p := dense.teachers(im, sizes)) is not None
    ]
    if len(samples) < 12:
        return None
    indices, selected, pairs = zip(*samples, strict=True)
    pairs = np.stack(pairs)
    result = dense.train(selected, pairs, seed), pairs, selected
    return (*result, indices) if with_indices else result


def merge(result, index, proposals, shape):
    from . import site_template_completion as compact

    baseline = result[-1][:, index]
    choices = np.column_stack([baseline, np.ones_like(baseline)])
    existing = compact.masks((*result[:-1], choices), shape)
    for (prior, region), options in zip(existing, proposals, strict=True):
        if prior.any():
            yield [prior] * 3
        elif options is None:
            yield [region] * 3
        else:
            yield options
