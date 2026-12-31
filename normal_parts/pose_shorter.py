"""Measure shortened parts by fitting a common prefix and estimating the visible end."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from . import endpoint_direction, pose_support
from .pose_shortfall import SEEDS


def prefix(gray, q, sizes, span, reference):
    """Align the shared end while leaving the opposite end unconstrained."""
    _, _, origin, axis, _ = q
    angles = np.arctan2(axis[1], axis[0]) + np.linspace(-0.48, 0.48, 25)
    axes = np.column_stack([np.cos(angles), np.sin(angles)])
    dy, dx = np.meshgrid(np.linspace(-span, span, 11), np.linspace(-span, span, 11))
    starts = (
        origin
        + axes[:, None, :] * dx.reshape(-1, 1)
        + axes[:, None, ::-1] * [1, -1] * dy.reshape(-1, 1)
    )
    starts = starts.reshape(-1, 2)
    axes = np.repeat(axes, dx.size, axis=0)
    y, x = np.mgrid[-0.30:0.30:17j, -0.1:1.65:60j]
    scores = []
    # Keep each remap below OpenCV's row limit.
    for indices in np.array_split(np.arange(len(axes)), 2):
        grid = starts[indices, None, None] + sizes.min() * (
            x[:, :24, None] * axes[indices, None, None]
            + y[:, :24, None] * axes[indices, None, None, ::-1] * [1, -1]
        )
        patches = cv.remap(
            gray, grid.reshape(-1, 24, 2).astype("f"), None, cv.INTER_LINEAR
        ).reshape(len(indices), 17, 24)
        scores.append(endpoint_direction.correlation(patches, reference, 0.55))
    sim = np.concatenate(scores)
    j = sim.argmax()
    return starts[j], axes[j], sim[j]


def endpoint(prob):
    """Choose the prefix maximizing expected pixel agreement."""
    return int(np.argmax(np.cumsum(prob - 0.5))) + 1


@torch.no_grad()
def measure(gray, q, model, reference, support, *, align=True):
    sizes, span = model.sizes, model.span
    o, a, v = prefix(gray, q, sizes, span, reference) if align else (q[2], q[3], 0.0)
    p = pose_support.sample(gray, o[None], a[None], sizes, span)
    z = torch.tensor(p, dtype=torch.float32) / 128 - 1
    if support.mode != "raw":
        z = pose_support.detail(z)
    prob = np.mean([net(z).sigmoid().numpy()[0, 0] for net in support.nets.values()], 0)
    x = pose_support.positions(sizes, span)
    prob = prob[(x >= 0) & (x < sizes.max() + 1)]
    length = endpoint(prob)
    return o, a, v, length, prob[:length].mean()


def observations(image, row, revision, support, *, align=True):
    model = revision.model
    if not model.inventory:
        return None
    if any(len(row[s]) != len(model.inventory) for s in SEEDS):
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    pair = pose_support.aligned(revision, image, row)
    ref = revision.direction.reference.mean(0)
    return {
        s: [measure(gray, q, model, ref, support, align=align) for q in poses]
        for s, poses in pair.items()
    }


def limits(healthy):
    rows = [r for r in healthy if r is not None]
    if not rows:
        return None
    shortest = min(max(min(q[3] for q in r[s]) for s in SEEDS) for r in rows)
    confidence = min(q[4] for r in rows for row in r.values() for q in row)
    return shortest, confidence


def remaining_length(complete, expected):
    """Match intact instances first. Show the longest plausible missing extent."""
    cost = abs(np.asarray(complete)[:, None] - expected[None, :])
    _, used = linear_sum_assignment(cost)
    return np.delete(expected, used).max()


def render(row, model, threshold, shape, *, verify=True):
    length, confidence = threshold
    if verify and any(q[4] < confidence for q in row):
        return None
    small = [i for i, q in enumerate(row) if q[3] < length]
    if not small:
        return None
    sizes = model.sizes
    target = remaining_length(
        [q[3] for q in row if q[3] >= length], sizes[list(model.inventory)]
    )
    mask = np.zeros(shape, "B")
    for i in small:
        o, a, _, visible, _ = row[i]
        if visible >= target:
            return None
        side = a[::-1] * [1, -1] * model.span / 2
        points = [
            o + a * v + sign * side for sign in (-1, 1) for v in (visible, target)
        ]
        cv.fillConvexPoly(mask, cv.convexHull(np.rint(points).astype("i")), 1)
    return mask > 0


def proposals(pair, model, threshold, shape, *, verify=True):
    if pair is None or threshold is None:
        return {}
    masks = {s: render(pair[s], model, threshold, shape, verify=verify) for s in SEEDS}
    a, b = masks.values()
    if a is None or b is None or 2 * np.count_nonzero(a & b) <= max(a.sum(), b.sum()):
        return {}
    return masks


def replace_area(area, proposed, budget):
    return proposed > 0 and (area * 2 < proposed or area > budget)


@dataclass
class Shorter:
    revision: object
    support: object
    threshold: tuple

    @classmethod
    def fit(cls, revision, support, valid, held):
        if support is None:
            return None
        threshold = limits(
            observations(im, row, revision, support)
            for im, row in zip(valid, held, strict=True)
        )
        if threshold is None:
            return None
        return cls(revision, support, threshold)

    def predict(self, image, row, prior, seed):
        model = self.revision.model
        budget = model.span * sum(model.sizes[k] for k in model.inventory)
        area = prior.sum()
        pair = observations(image, row, self.revision, self.support)
        mask = proposals(pair, model, self.threshold, prior.shape).get(seed)
        if mask is not None and replace_area(area, mask.sum(), budget):
            return mask
        return prior
