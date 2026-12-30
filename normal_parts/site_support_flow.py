"""Model normal surface variation in the coordinate frame of each support."""

import cv2 as cv
import numpy as np
import torch

from . import bridge
from . import site_aligned_support as alignment
from . import site_item_density as density
from .data import load_normals, read

POLICIES = ("span_group", "support_density", "support_texture", "support_joint")


def features(tile):
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    color = np.dstack(
        [gray, np.ptp(tile, axis=2), tile[..., 2].astype("f") - tile[..., 0]]
    )
    mean = cv.blur(color, (5, 5))
    fields = [mean, cv.blur(color, (15, 15)) - mean]
    for width in (3, 9):
        detail = np.abs(color - cv.blur(color, (width, width)))
        fields.extend(cv.blur(detail, (n, n)) for n in (5, 13))
    return np.dstack(fields)[2::4, 2::4].copy()


def describe(image, model, registration):
    return [
        (label, features(tile), matrix)
        for label, tile, matrix in registration.aligned(model.orient(image), model)
    ]


def fit(rows, margin, seed):
    groups = {}
    for row in rows:
        for label, x, _ in row:
            if min(x.shape[:2]) > 2 * margin:
                groups.setdefault(label, []).append(x)
    if not groups:
        return None
    stats = {}
    bank = []
    for label, items in groups.items():
        mean = np.mean(items, 0)
        sd = np.std(items, 0).clip(1)
        stats[label] = mean, sd
        for x in items:
            bank.append(
                ((x - mean) / sd)[margin:-margin, margin:-margin].reshape(-1, 18)
            )
    return stats, density.fit(np.concatenate(bank), seed)


@torch.no_grad()
def responses(row, model):
    stats, (net, mu, scale) = model
    for label, x, matrix in row:
        if label not in stats:
            continue
        mean, sd = stats[label]
        z = (x - mean) / sd
        raw = net((torch.from_numpy(z) - mu) / scale).numpy()
        likelihood = cv.blur(np.log1p(raw.clip(0)), (5, 5))
        light = cv.blur(z[..., 0].clip(0), (5, 5))
        texture = cv.blur(z[..., 9].clip(0), (5, 5))
        yield matrix, (likelihood, (likelihood * light * texture) ** (1 / 3))


def strongest(row, model, margin):
    best = [None, None]
    for matrix, fields in responses(row, model):
        for i, field in enumerate(fields):
            inner = field[margin:-margin, margin:-margin]
            peak = inner.max()
            if best[i] is None or peak > best[i][0]:
                point = tuple(
                    np.array(np.unravel_index(inner.argmax(), inner.shape)) + margin
                )
                best[i] = (peak, point, field, matrix)
    return best


def project(choice, limit, shape):
    if choice is None or choice[0] <= limit:
        return None
    peak, point, field, matrix = choice
    _, labels = cv.connectedComponents((field > 0.4 * peak).astype("B"))
    mask = (labels == labels[point]).astype("f")
    transform = matrix @ np.array([[4, 0, 2], [0, 4, 2], [0, 0, 1]])
    return cv.warpAffine(mask, transform, shape[::-1]) > 0.5


def inspect(root, paths, areas, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    span = bridge.Bridge.learn(train, val, seed)
    if span is None:
        return
    reg = alignment.Registration.learn(train, span)
    if reg is None:
        return
    margin = max(1, round(reg.margin / 4))
    rows = [describe(im, span, reg) for im in train]
    model = fit(rows, margin, seed)
    if model is None:
        return
    limits = np.zeros(2)
    rows.extend(describe(im, span, reg) for im in val)
    for row in rows:
        for j, choice in enumerate(strongest(row, model, margin)):
            if choice is not None:
                limits[j] = max(limits[j], choice[0])
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None, None
            continue
        image = read(path)
        row = describe(image, span, reg)
        choices = strongest(row, model, margin)
        shape = span.orient(image).shape[:2]
        masks = [project(c, t, shape) for c, t in zip(choices, limits, strict=True)]
        if span.axis:
            masks = [None if mask is None else mask.T for mask in masks]
        direct, joint = masks
        yield direct, joint, joint if joint is not None else direct
