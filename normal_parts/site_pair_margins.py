"""Estimate missing or excess support margins in each body's local coordinates."""

import numpy as np
from scipy.spatial import cKDTree

from . import site_link_edit as edit
from . import site_paired_surfaces as surfaces


def observe(image):
    rows = surfaces.bodies(image)
    if rows[1, 5] <= 0:
        return None
    pair = rows[:2][rows[:2, 0].argsort()]
    link = surfaces.link(image, pair)
    if link is None:
        return None
    mask = surfaces.trace(image, *link)
    if mask is None:
        return None
    y, x = np.nonzero(mask)
    offsets = []
    for row, sign in zip(pair, (1, -1), strict=True):
        angle = np.deg2rad(row[4])
        c, s = np.cos(angle), np.sin(angle)
        dx, dy = x - row[0], y - row[1]
        # Measure the attachment at the near end of the traced ridge.
        near = np.argsort(sign * (dx * c + dy * s))[: max(1, round(len(x) * 0.04))]
        offsets.append(np.median((dy * c - dx * s)[near]))
    sample = np.r_[pair[:, 3], offsets, link[0]]
    return pair, mask, sample, rows[2, 5], len(x) / (1 + np.ptp(x))


def outline(observation, prediction, *, bounded=True):
    pair, mask, sample, _, width = observation
    out = mask.astype("B")
    for i, row in enumerate(pair):
        h = row[3]
        delta = prediction[i, 0] - h
        margins = h / 2 + sample[i + 2] * np.array([1, -1])
        reach = np.full(2, abs(delta))
        if bounded:
            feasible = (
                prediction[i, 3:] - margins
                if delta > 0
                else margins - prediction[i, 1:3]
            )
            reach = np.clip(feasible, 0, abs(delta))
        for edge, d in enumerate(reach):
            if d > width / 2:
                end = edge + (2 * edge - 1) * np.sign(delta) * d / h
                pad = width / (4 * h)
                surfaces.paint(
                    out, row, 0, 1, min(edge, end) - pad, max(edge, end) + pad
                )
    return out.astype(bool)


def review(images, axis, *, bounded=True):
    train, val, test = (ims.swapaxes(1, 2) if axis else ims for ims in images)
    batches = [
        [o for im in ims if (o := observe(im)) is not None] for ims in (train, val)
    ]
    if any(
        len(batch) <= len(ims) / 2
        for batch, ims in zip(batches, (train, val), strict=True)
    ):
        return {}
    healthy = batches[0] + batches[1]
    minimum = 0.75 * min(o[0][:, 5].min() for o in healthy)
    if max(o[3] for o in healthy) >= minimum:
        return {}
    width = max(o[4] for o in healthy)
    rows, validation = [np.stack([o[2] for o in batch]) for batch in batches]
    lookup = cKDTree(rows[:, 4:])
    tolerance = max(10, 2 * lookup.query(validation[:, 4:])[0].max())
    candidates = {}
    for i, im in enumerate(test):
        obs = observe(im)
        if obs is None:
            continue
        pair, _, sample, third, thickness = obs
        if (
            third < minimum <= pair[:, 5].min()
            and thickness <= width
            and lookup.query(sample[4:])[0] <= tolerance
        ):
            candidates[i] = obs
    if not candidates:
        return {}
    normal = np.vstack([rows, validation])
    samples = np.stack([o[2] for o in candidates.values()])
    changes = {}
    for column, seed in enumerate((42, 7), 2):
        for partner in (True, False):
            model = edit.fit(rows, seed, partner=partner)
            limit = abs(edit.predict(model, normal)[:, :, 0] - normal[:, :2]).max() + 2
            predictions = edit.predict(model, samples)
            for (i, obs), pred in zip(candidates.items(), predictions, strict=True):
                if (i, column) in changes or abs(
                    pred[:, 0] - obs[2][:2]
                ).max() <= limit:
                    continue
                mask = outline(obs, pred, bounded=bounded)
                changes[i, column] = mask.T if axis else mask
    return changes
