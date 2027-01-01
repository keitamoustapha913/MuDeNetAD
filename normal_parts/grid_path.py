"""Learn an expected extension axis from the component and trace the observed path."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .grid_extension import geometry, samples, strength
from .grid_fragment import grid_loader, normal_grid
from .grid_instances import GROUPS, count, read, sections


def trace(A, length):
    """Follow the highest scoring continuous path with a penalty for sideways steps."""
    b, _, r = A.astype("f").transpose(3, 0, 1, 2)
    signal = np.minimum((r - b - 9) / 20, (r - 42) / 35).clip(0, 1)
    signal = (signal[:, :-2] + signal[:, 1:-1] + signal[:, 2:]) / 3
    n, h, _ = signal.shape
    center = h // 2 - 1  # Three-row averaging shifts the center by one row.
    y = np.arange(h) - center
    v = -0.4 * abs(y)[None, :] + signal[:, :, 3]
    steps = []
    for j in range(4, 2 * length - 1):
        prev = np.stack([np.roll(v, 1, 1) - 0.18, v, np.roll(v, -1, 1) - 0.18])
        steps.append(prev.argmax(0).astype("i") - 1)
        v = prev.max(0) + signal[:, :, j] - 0.003 * abs(y)
        v[:, [0, -1]] = -100
    k = v.argmax(1)
    out = [k]
    for step in steps[::-1]:
        k = k + step[np.arange(n), k]
        out.append(k)
    path = np.stack(out[::-1], 1)
    mass = signal[np.arange(n)[:, None], path, np.arange(3, 2 * length - 1)]
    return path - center, mass.mean(1)


def measure(ims, xy, geo, body):
    crops, rows = samples(ims, xy, geo)
    if not rows:
        return None
    start, center, length, _, _ = geo
    far = np.where(body)[1].min()
    radius = round(0.75 * length)
    features = []
    strips = []
    for i, _, M in rows:
        shifted = M.copy()
        shifted[:, :2] *= 0.5
        strips.append(
            cv.warpAffine(
                ims[i],
                shifted,
                (2 * length + 8, 4 * radius + 2),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            )
        )
        R = M.copy()
        R[:, 2] -= R[:, :2] @ [start, center - radius]
        aligned = cv.warpAffine(
            ims[i], R, body.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        patch = aligned[max(0, center - 8) : center + 9, max(0, far - 3) : start + 4]
        features.append(np.ptp(patch, 2).ravel())
    paths, mass = map(
        np.concatenate,
        zip(
            *(
                trace(np.stack(strips[i : i + 256]), length)
                for i in range(0, len(rows), 256)
            ),
            strict=True,
        ),
    )
    return (
        rows,
        paths,
        mass,
        np.stack(features).astype("f") / 255,
        strength(crops[:, 0]),
        strength(crops[:, 1]),
    )


def design(width):
    return np.stack([np.ones(width), np.arange(3, width + 3)])


def fit_axis(batch):
    _, paths, mass, features, _, _ = batch
    sel = (mass > 0.65) & (abs(paths[:, -1]) < 6)
    if not sel.any():
        return None
    x = features[sel].astype("d")
    target = paths[sel] @ np.linalg.pinv(design(paths.shape[1]))
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 5, x.T @ target)


def scores(batch, weights):
    _, p, m, x, fw, rv = batch
    axis = weights(x) if callable(weights) else x @ weights
    expected = axis @ design(p.shape[1])
    deviation = abs(p - expected).mean(1)
    mid = p.shape[1] // 2
    curve = abs(
        p[:, mid - 3 : mid + 3].mean(1) - 0.5 * (p[:, :3].mean(1) + p[:, -3:].mean(1))
    )
    reliable = (m > 0.6) & (rv < 0.98)
    return (
        np.where(reliable & (fw < 0.98), deviation, 0),
        np.where(reliable & (fw < 1), curve, 0),
        axis,
    )


def draw(path, M, axis, shape):
    length = len(path) + 4
    y, x = np.indices((4 * round(0.75 * (length // 2)) + 2, length + 8))
    y -= len(y) // 2 - 1
    d = np.interp(x, np.arange(3, length - 1), path)
    R = M.copy()
    R[:, 2] *= 2
    masks = []
    for a, b in [(0, 0), axis]:
        mask = (
            ((abs(y - d) <= 2.5) | (abs(y - (a + b * x)) <= 2.5))
            & (x >= 5)
            & (x <= length)
        )
        masks.append(cv.warpAffine(mask.astype("f"), R, shape[::-1]) > 0.45)
    return masks


def fit_path(normal, val, xy, model, estimator=fit_axis):
    geo = geometry(model)
    if geo is None:
        return None

    def observe(ims):
        return measure(ims, xy, geo, model[0])

    batch = observe(normal)
    if batch is None:
        return None
    weights = estimator(batch)
    if weights is None:
        return None
    limits = np.zeros(2)
    for data in (batch, observe(val)):
        if data is not None:
            a, b, _ = scores(data, weights)
            limits = np.maximum(limits, [1.5 * a.max(), 2 * b.max()])
    limits = np.maximum(limits, [1.0, 1.0])
    return geo, weights, limits


def proposals(ims, xy, model, fitted):
    geo, weights, limits = fitted
    selected = {}
    data = measure(ims, xy, geo, model[0])
    if data is None:
        return selected
    rows, traces = data[:2]
    a, b, axis = scores(data, weights)
    ratios = np.maximum(a / limits[0], b / limits[1])
    for k in np.argsort(ratios)[::-1]:
        if ratios[k] <= 1:
            break
        i, _, M = rows[k]
        if i in selected or abs(traces[k, 0]) > 3:
            continue
        im = ims[i]
        start, center, length, *_ = geo
        x, y = M[:, :2] @ [center - start, round(0.75 * length)] + M[:, 2]
        cell = next(
            (c for c in sections(im, xy)[0] if c[0] <= x < c[2] and c[1] <= y < c[3]),
            None,
        )
        if cell is None:
            continue
        l, t, r, bot = cell
        if (np.ptp(im[t:bot, l:r], 2) > 65).sum() > 1.5 * model[0].sum():
            continue
        opts = draw(traces[k], M, axis[k], tuple(2 * n for n in im.shape[:2]))
        selected[i] = a[k], b[k], opts
    return selected


def collect(root, train=None, images=None):
    loader = grid_loader(root, train, images)
    if loader is None:
        return None
    paths, load = loader
    normal = load("train")
    grid = normal_grid(normal)
    if grid is None:
        return None
    xy, _, model = grid
    fitted = fit_path(normal, load("val"), xy, model)
    if fitted is None:
        return None
    limits = fitted[-1]
    records = {}
    for g in GROUPS:
        files = paths(g)
        ims = load(g)
        for i, (offset, curve, opts) in proposals(ims, xy, model, fitted).items():
            path = files[i]
            key = g + "/" + path.stem
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
                > 0
                for m in opts
            ]
            records[key] = [
                float(offset),
                float(curve),
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limits": limits.tolist(), "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
