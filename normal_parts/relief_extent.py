"""Estimate the extent of a depression given a learned surface peak."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .surface_relief import INTERIOR, crops, dent, project, response


def features(view, field, peak):
    y, x = peak
    yy, xx = np.indices(field.shape)
    dist = np.hypot(yy - y, xx - x)
    small = cv.resize(view.astype("f"), field.shape[::-1], interpolation=cv.INTER_AREA)
    mean = cv.blur(small, (15, 15))
    texture = np.abs(small - cv.blur(small, (3, 3)))
    return np.float32(
        np.dstack(
            [
                dist / 8,
                field / 4,
                (field - field[y, x]) / 4,
                (small - mean) / 32,
                texture / 16,
                small / 128 - 1,
            ]
        )
    )


def footprint(original, changed, depth):
    """Include the visible slope around a simulated depression in the target."""
    return np.maximum(depth, np.any(original != changed, axis=2).astype("f"))


def fit(fitted, train, seed, *, visible=False):
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for im in train:
        views = crops(im, fitted.detector.locate(im)[0][:-1], fitted.radius)
        modified, labels = zip(*(dent(view, rng) for view in views), strict=True)
        for original, view, label, field in zip(
            views,
            modified,
            labels,
            response(fitted.model, np.stack(modified)),
            strict=True,
        ):
            target = cv.resize(label, (64, 64), interpolation=cv.INTER_AREA)
            peak = np.unravel_index(
                np.where(INTERIOR, field, -np.inf).argmax(), field.shape
            )
            if target[peak] < 0.1:
                continue
            data = features(view, field, peak)
            near = data[:, :, 0] <= 2
            xs.append(data[near])
            if visible:
                target = cv.resize(
                    footprint(original, view, label),
                    (64, 64),
                    interpolation=cv.INTER_AREA,
                )
            ys.append(target[near])
    if not xs:
        raise ValueError("No localized simulated changes")
    X = torch.from_numpy(np.concatenate(xs))
    Y = torch.from_numpy(np.concatenate(ys)).float()
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(X.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(600):
        ids = torch.randint(len(X), (1024,))
        pred = model(X[ids]).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(pred, Y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), len(xs)


def connected(mask, peak):
    _, labels = cv.connectedComponents(np.uint8(mask))
    return (labels == labels[peak]) & mask


@torch.no_grad()
def proposals(model, view, field, limit):
    seeds = (field > limit) & INTERIOR
    if not seeds.any():
        return
    peak = np.unravel_index(np.where(INTERIOR, field, -np.inf).argmax(), field.shape)
    data = features(view, field, peak)
    learned = model(torch.from_numpy(data)).numpy()[:, :, 0]
    dist = cv.distanceTransform(np.uint8(~seeds), cv.DIST_L2, 5)
    _, labels = cv.connectedComponents(np.uint8(field > min(limit, 0)))
    base = np.isin(labels, np.unique(labels[seeds])) & (dist <= 10)
    wider = base | (connected(field > min(limit, -2), peak) & (dist <= 10))
    predicted = connected(((learned > 0) & (data[:, :, 0] <= 2)) | seeds, peak)
    return {
        "base": base,
        "lower": wider,
        "dilate": cv.dilate(
            np.uint8(base), cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        )
        > 0,
        "learned": predicted,
        "union": base | predicted,
    }


def masks(fitted, model, image):
    points = fitted.detector.locate(image)[0][:-1]
    views = crops(image, points, fitted.radius)
    fields = response(fitted.model, views)
    result = {}
    for mode, limit in zip(("max", "q97"), fitted.limits[:, 0], strict=True):
        for point, view, field in zip(points, views, fields, strict=True):
            for name, mask in (proposals(model, view, field, limit) or {}).items():
                key = mode + "_" + name
                result.setdefault(key, np.zeros(image.shape[:2], bool))
                result[key] |= project(mask, point, fitted.radius, image.shape[:2])
    return result
