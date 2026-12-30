"""Model normal patch appearance given its position within a discovered item."""

import cv2 as cv
import numpy as np
import torch

from . import site_item_density as density
from . import site_item_depth as depth


def locations(mode):
    if mode == "plain":
        return None
    y, x = (np.indices(density.SUPPORT.shape, dtype="f") - 12.5) / 12
    radius = np.hypot(x, y)
    if mode == "radius":
        return torch.from_numpy(radius[..., None])
    if mode == "zero":
        return torch.zeros((*radius.shape, 3))
    if mode == "xy":
        return torch.from_numpy(np.stack([x, y, radius], -1))
    raise ValueError(f"Unknown location mode: {mode}")


def predict(bank, query, seed, mode, *, steps=1200):
    features = locations(mode)
    context = None if features is None else features[density.SUPPORT]
    net, mean, sd = density.fit(bank, seed, steps=steps, context=context)
    halo = cv.dilate(density.INTERIOR.astype("B"), np.ones((3, 3), "B")) > 0
    values = (torch.from_numpy(query[:, :, halo[density.SUPPORT]]) - mean) / sd
    outputs = []
    with torch.no_grad():
        for batch in values.split(8):
            pos = None if features is None else features[halo].expand(*batch.shape[:-1], -1)
            outputs.append(net(batch, pos))
    scores = np.zeros((*query.shape[:2], *halo.shape), "f")
    scores[:, :, halo] = torch.cat(outputs).numpy()
    for field in scores.reshape(-1, *halo.shape):
        cv.blur(field, (3, 3), dst=field)
    scores[:, :, ~density.INTERIOR] = 0
    return scores


def centers(image, cell, params):
    small = cv.resize(image, cell.shape[::-1], interpolation=cv.INTER_AREA)
    pts = depth.interior.centers(small, cell, *params)
    if not pts:
        return None
    h, w = image.shape[:2]
    return np.array(
        [[x * w / cell.shape[1], y * h / cell.shape[0], score] for x, y, score in pts]
    )


def consensus(scores, n):
    """Two of three models must exceed their own healthy maximum at one site."""
    ratios = []
    for response in scores:
        limit = response[:n].max()
        if limit <= 0 or not np.isfinite(limit):
            return np.zeros_like(response[n:])
        ratios.append(response[n:] / limit)
    return np.median(np.stack(ratios), axis=0)


def contours(bank, query):
    """Use nearest-neighbor distance to outline only the selected items."""
    from scipy.spatial import cKDTree

    x = bank.reshape(-1, 18)
    scale = x.std(0).clip(1e-6)
    tree = cKDTree(x / scale)
    halo = cv.dilate(density.INTERIOR.astype("B"), np.ones((3, 3), "B")) > 0
    values = query[:, halo[density.SUPPORT]]
    distances = tree.query(values / scale, k=3, eps=0.5, workers=2)[0]
    scores = np.zeros((len(query), *halo.shape), "f")
    scores[:, halo] = np.sqrt(np.mean(distances**2, axis=-1))
    for field in scores:
        cv.blur(field, (3, 3), dst=field)
    scores[:, ~density.INTERIOR] = 0
    return scores


def outline(bank, test, points, radius, shape, scores, occupied):
    selected = []
    for j, rows in enumerate(scores):
        for i, row in enumerate(rows):
            if occupied[i, j] or row.max() <= 1:
                continue
            obj = np.unravel_index(row.argmax(), row.shape)[0]
            selected.append((i, j, obj))
    if not selected:
        return {}
    fields = contours(bank, np.stack([test[i, obj] for i, _, obj in selected]))
    changes = {}
    for (i, j, obj), field in zip(selected, fields, strict=True):
        y, x = np.unravel_index(scores[j][i, obj].argmax(), field.shape)
        if field[y, x] <= 0:
            continue
        changes[i, j] = density.outline(
            scores[j][i, obj : obj + 1],
            1,
            points[i][obj : obj + 1],
            radius,
            shape,
            contour=field[None],
        )
    return changes


def review(images, group, occupied, *, mode="xy", starts=3):
    from .site_gap_context import regions

    train, val, test = images
    if starts < 1 or starts % 2 == 0:
        raise ValueError("Voting needs a positive odd number of models")
    if occupied.all():
        return {}
    changes = {}
    for cell, params, _, radius in regions(train, group):
        batches = [train[::3], val, test]
        points = [[centers(im, cell, params) for im in batch] for batch in batches]
        if any(p is None for batch in points[:2] for p in batch):
            continue
        indices = [i for i, p in enumerate(points[2]) if p is not None]
        if not indices:
            continue
        points[2] = [points[2][i] for i in indices]
        batches[2] = [test[i] for i in indices]
        bank, held, samples = [
            np.stack(
                [
                    density.samples(im, p, radius, spare=False)
                    for im, p in zip(batch, pts, strict=True)
                ]
            )
            for batch, pts in zip(batches, points, strict=True)
        ]
        query = np.concatenate([held, samples])
        scores = [
            consensus(
                (predict(bank, query, seed + k, mode) for k in range(starts)), len(val)
            )
            for seed in (42, 7)
        ]
        proposals = outline(
            bank, samples, points[2], radius, train.shape[1:3], scores, occupied[indices]
        )
        for (i, j), mask in proposals.items():
            key = indices[i], j
            changes[key] = changes.get(key, False) | mask
    return changes
