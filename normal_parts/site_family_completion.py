"""Combine recurring compact types and freely oriented length classes."""

import cv2 as cv
import numpy as np

from . import extent_sets
from . import site_template_completion as compact


def views(image, proposals, sizes):
    """Align each plausible contour along its long axis, preserving relative width."""
    a = proposals[np.min(abs(proposals[:, :1] / sizes - 1), axis=1) < 0.09]
    if not len(a):
        return a, np.empty((0, 11, 35), "f")
    v = np.stack([np.cos(a[:, 4]), np.sin(a[:, 4])], 1)[:, None, None]
    y, x = np.mgrid[-5:6, -17:18]
    grid = (
        a[:, None, None, 2:4]
        + (
            v * x[..., None] * a[:, None, None, :1]
            + v[..., ::-1] * [1, -1] * y[..., None] * min(sizes)
        )
        / 30
    )
    z = (
        cv.remap(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            grid.astype("f").reshape(-1, 35, 2),
            None,
            cv.INTER_LINEAR,
        )
        .reshape(len(a), 11, 35)
        .astype("f")
    )
    z -= z.mean((1, 2), keepdims=True)
    z /= np.linalg.norm(z, axis=(1, 2), keepdims=True).clip(1)
    return a, z


def pattern(samples):
    z = np.concatenate([patches for _, patches in samples])
    if not len(z):
        return None
    reverse = z[:, :, :9].sum((1, 2)) < z[:, :, -9:].sum((1, 2))
    z[reverse] = z[reverse, ::-1, ::-1]
    t = np.median(z, axis=0)
    norm = np.linalg.norm(t)
    return t / norm if norm > 0 else None


def similarities(z, template):
    return np.maximum(
        (z * template).sum((1, 2)), (z * template[::-1, ::-1]).sum((1, 2))
    )


def evidence(sample, template, sizes):
    a, z = sample
    scores = similarities(z, template)
    best = np.full(len(sizes), -1.0)
    np.maximum.at(best, abs(a[:, :1] / sizes - 1).argmin(1), scores)
    return best


def thresholds(train, validation):
    floor = np.minimum(np.percentile(train, 1, axis=0), validation.min(0))
    return floor if floor.min() > 0 else None


def combine(types, present):
    """Each absent length leaves a blank slot. Each compact part has one type."""
    n, k, _ = types.shape
    d = present.shape[1]
    joint = np.zeros((n, k + d, 2 + d), "f")
    joint[:, :k, :2] = np.concatenate([types, 1 - types], 2)
    joint[:, k:, 2:] = np.eye(d)[None] * present[:, :, None]
    return joint


def evaluate(images, result, nets):
    train, val, test = images
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::3]])
    if len(sizes) < 2 or result is None:
        return sizes, None

    def scan(ims):
        return (views(im, extent_sets.proposals(im), sizes) for im in ims)

    samples = list(scan(train))
    template = pattern(samples)
    if template is None:
        return sizes, None

    def scores(items):
        return np.stack([evidence(item, template, sizes) for item in items])

    train_scores, val_scores = scores(samples), scores(scan(val))
    floor = thresholds(train_scores, val_scores)
    if floor is None:
        return sizes, None
    return sizes, (
        floor,
        decisions(
            images,
            result,
            nets,
            [train_scores, val_scores, scores(scan(test))],
            floor,
        ),
        template,
    )


def decisions(images, result, nets, scores, floor):
    points, _, radius, _, baseline = result
    expected, codes = compact.partition(
        [
            compact.features(ims, rows, radius)
            for ims, rows in zip(images, points, strict=True)
        ]
    )
    joint = [combine(c, s >= floor) for c, s in zip(codes, scores, strict=True)]
    _, flags = compact.alarms(joint, nets)
    missing = (scores[2] < floor).any(1)
    direct = missing | (codes[2].sum((1, 2)) != expected)
    return np.column_stack([baseline[:, 4:6], missing, flags[:, 5:7], direct])


def repeated_outline(image, sizes, template, floor):
    """If the strongest two distinct matches share a type, mark both candidates."""
    a, z = views(image, extent_sets.proposals(image), sizes)
    scores = similarities(z, template)
    kinds = abs(a[:, :1] / sizes - 1).argmin(1)
    pair = []
    for i in scores.argsort()[::-1]:
        if scores[i] < floor[kinds[i]]:
            continue
        if pair and np.linalg.norm(a[i, 2:4] - a[pair[0], 2:4]) < min(sizes) * 0.32:
            continue
        pair.append(i)
        if len(pair) == 2:
            break
    if len(pair) < 2 or kinds[pair[0]] != kinds[pair[1]]:
        return None
    mask = np.zeros(image.shape[:2], "B")
    for length, width, x, y, theta, _ in a[pair]:
        corners = cv.boxPoints(((x, y), (length, width), np.rad2deg(theta)))
        cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0
