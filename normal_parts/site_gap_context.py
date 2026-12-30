"""Learn exposed surface appearance from the spaces between repeated items."""

import cv2 as cv
import numpy as np
import torch

from . import site_gap_reflection as gap
from . import site_item_depth as depth


def learn(train, cell, count, radius):
    """Use distance to recurring item centers as noisy labels for two colors."""
    y, x = np.indices(cell.shape)
    samples = [[], []]
    for image in train[::6]:
        small = cv.resize(image, cell.shape[::-1], interpolation=cv.INTER_AREA)
        centers = depth.interior.centers(small, cell, count, radius)
        if not centers:
            continue
        distance = np.minimum.reduce(
            [np.hypot(y - v, x - u) for u, v, _ in centers]
        ) / radius
        for bank, mask in zip(samples, [distance < 0.6, distance > 1.2], strict=True):
            bank.append(small[mask & cell])
    if any(sum(map(len, bank)) < 2 for bank in samples):
        return None
    inner, outer = [np.concatenate(bank).astype("f") for bank in samples]
    a, b = inner.mean(0), outer.mean(0)
    covariance = np.cov(inner.T) + np.cov(outer.T) + np.eye(3)
    weights = np.linalg.solve(covariance, b - a)
    return weights.astype("f"), float(weights @ ((a + b) / 2))


def surface(image, part, model):
    weights, bias = model
    mask = part & (cv.transform(image.astype("f"), weights[None]) > bias)
    return cv.erode(mask.astype("B"), np.ones((7, 7), "B")) > 0


@torch.no_grad()
def responses(image, part, model, radius, nets, segment=surface):
    mask = segment(image, part, model)
    x = gap.features(image)[mask]
    raw = np.zeros((*mask.shape, len(nets) + 1), "f")
    raw[mask, 0] = x[:, 0]
    for j, net in enumerate(nets, 1):
        raw[mask, j] = net(torch.from_numpy(x)).flatten().relu().numpy()
    return cv.blur(raw, (radius, radius)), mask


def regions(train, group):
    cells = depth.layout(group, train)
    if cells is None:
        return
    points = np.stack([depth.inventory.peaks(im, group) for im in train])
    for cell in cells:
        params = depth.inventory.scale(points, cell)
        if params is None:
            continue
        part = cv.resize(
            cell.astype("B"), train.shape[1:3][::-1], interpolation=cv.INTER_NEAREST
        ) > 0
        radius = round(params[1] * train.shape[2] / cell.shape[1])
        yield cell, params, part, radius


def proposals(images, args, segment=surface):
    train, validation, test = images
    ceilings = np.max(
        [
            responses(im, *args, segment=segment)[0].max((0, 1))
            for batch in (train, validation)
            for im in batch
        ],
        axis=0,
    )
    for i, image in enumerate(test):
        scores, mask = responses(image, *args, segment=segment)
        for j, limit in enumerate(ceilings):
            region = gap.outline(scores[:, :, j], mask, limit)
            if region is not None and region.any():
                yield i, j, region


def review(images, group, *, learned=True):
    """Return separate raw brightness and synthetic reflection proposals."""
    train = images[0]
    changes = {}
    for cell, params, part, radius in regions(train, group):
        model = learn(train, cell, *params) if learned else gap.threshold(train, part)
        if model is None:
            continue
        segment = surface if learned else gap.surface
        nets = [
            gap.fit(train, part, model, seed, segment=segment) for seed in (42, 7)
        ]
        if any(net is None for net in nets):
            continue
        args = part, model, radius, nets
        for i, j, mask in proposals(images, args, segment):
            changes[i, j] = changes.get((i, j), False) | mask
    return changes


def select(changes, method):
    """Choose one outline per photo and seed without looking at annotations."""
    if method == "agreement":
        return {
            (i, j - 1): changes[i, 0]
            for (i, j), mask in changes.items()
            if j > 0 and (i, 0) in changes and (mask & changes[i, 0]).any()
        }
    if method not in ("ridge", "neural"):
        raise ValueError(f"Unknown reflection method: {method}")
    selected = {}
    if method != "neural":
        for (i, j), mask in changes.items():
            if j == 0:
                selected[i, 0] = selected[i, 1] = mask
    if method != "ridge":
        for (i, j), mask in changes.items():
            if j > 0:
                selected[i, j - 1] = mask
    return selected
