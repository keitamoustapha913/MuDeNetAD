"""Estimate missing or excess support margins in each body's local coordinates."""

import numpy as np
from scipy.spatial import cKDTree

from . import site_link_edit as edit
from . import site_paired_surfaces as surfaces


def attachment(row, sign, x, y):
    angle = np.deg2rad(row[4])
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = x - row[0], y - row[1]
    # Measure the attachment at the near end of the traced ridge.
    near = np.argsort(sign * (dx * c + dy * s))[: max(1, round(len(x) * 0.04))]
    return np.median((dy * c - dx * s)[near])


def loose_end(image, row, sites):
    """Trace outward from the surviving body toward the vacant site."""
    side = int(abs(sites - row[0]).argmin())
    sign = 1 - 2 * side
    edge = np.zeros(6)
    edge[0] = 0 if side else image.shape[1]
    link = surfaces.link(image, [row, edge])
    if link is None:
        return None
    mask = surfaces.trace(image, *link)
    if mask is None:
        return None
    y, x = np.nonzero(mask)
    end = x.min() if side else x.max()
    if abs(end - sites[side]) <= abs(end - sites[1 - side]):
        return None
    thickness = len(x) / (1 + np.ptp(x))
    tip = np.median(y[abs(x - end) < max(1, round(thickness / 2))])
    offset = attachment(row, sign, x, y)
    # Only the surviving side is read by the opposite-side predictor.
    sample = np.zeros(7)
    sample[side] = row[3]
    sample[side + 2] = offset
    sample[4:] = link[0]
    return sample, side, end, tip, row[2], thickness


def vacant_mask(shape, observation, prediction):
    _, side, x, y, width, _ = observation
    height, top_lo, bottom_lo, top_hi, bottom_hi = prediction[1 - side]
    offset = (top_lo - bottom_lo + top_hi - bottom_hi) / 4
    if height <= 0 or abs(offset) > height / 2:
        return None
    mask = np.zeros(shape, "B")
    surfaces.paint(mask, [x, y - offset, width, height, 0, 0])
    return mask.astype(bool)


def observe(image, rows=None):
    if rows is None:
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
        offsets.append(attachment(row, sign, x, y))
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


def review(images, axis, *, bounded=True, loose_ends=False):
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
    sites = np.median([o[0][:, 0] for o in batches[0]], axis=0)
    vacant = {}
    candidates = {}
    for i, im in enumerate(test):
        bodies = surfaces.bodies(im)
        if loose_ends and bodies[1, 5] < minimum <= bodies[0, 5]:
            end = loose_end(im, bodies[0], sites)
            if (
                end is not None
                and end[-1] <= width
                and lookup.query(end[0][4:])[0] <= tolerance
            ):
                vacant[i] = end
            continue
        obs = observe(im, bodies)
        if obs is None:
            continue
        pair, _, sample, third, thickness = obs
        if (
            third < minimum <= pair[:, 5].min()
            and thickness <= width
            and lookup.query(sample[4:])[0] <= tolerance
        ):
            candidates[i] = obs
    if not candidates and not vacant:
        return {}
    normal = np.vstack([rows, validation])
    samples = np.array([o[2] for o in candidates.values()])
    changes = {}
    for column, seed in enumerate((42, 7), 2):
        for partner in (True, False):
            model = edit.fit(rows, seed, partner=partner)
            if partner and vacant:
                estimates = edit.predict(
                    model, np.stack([v[0] for v in vacant.values()])
                )
                for (i, end), pred in zip(vacant.items(), estimates, strict=True):
                    mask = vacant_mask(test.shape[1:3], end, pred)
                    if mask is not None:
                        changes[i, column] = mask.T if axis else mask
            if not candidates:
                break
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
