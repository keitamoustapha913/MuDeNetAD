"""Learn normal end widths and constrain decoded breaks to the observed cell."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .grid_extension import geometry, samples, strength
from .grid_fragment import fit, grid_loader, predict, search
from .grid_instances import GROUPS, count, read, sections


def clip(im, xy, point, mask):
    x, y = point
    for l, t, r, b in sections(im, xy)[0]:
        if l <= x < r and t <= y < b:
            out = np.zeros_like(mask)
            out[2 * t : 2 * b, 2 * l : 2 * r] = mask[2 * t : 2 * b, 2 * l : 2 * r]
            return out
    return mask


def widths(ims, xy, geo, body):
    crops, rows = samples(ims, xy, geo)
    if not rows:
        return []
    start, center, length, _, _ = geo
    far = np.where(body)[1].min()
    offset = [start, center - round(0.75 * length)]
    forward = strength(crops[:, 0])
    reverse = strength(crops[:, 1])
    out = []
    for k, (i, _, transform) in enumerate(rows):
        flipped = reverse[k] > 0.88 and forward[k] < 0.6
        if not flipped and forward[k] < 0.85:
            continue
        M = transform.copy()
        M[:, 2] -= M[:, :2] @ offset
        aligned = cv.warpAffine(
            ims[i], M, body.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        mass = np.ptp(aligned[center - 7 : center + 8], 2).astype("f")
        width = ((mass - 35) / 80).clip(0, 1).sum(0)
        first = width[max(0, far - 1) : far + 5].max()
        last = width[start - 5 : start + 2].max()
        value = first + last if flipped else first
        out.append((i, int(flipped), round(float(value), 4), M))
    return out


def end_mask(body, flipped, M, shape):
    first = np.where(body)[1].min()
    # The matched pose can reverse when the broad end loses material.
    target = body[:, ::-1] if flipped else body
    rim = target & (np.arange(body.shape[1]) < (first + 4 + flipped))
    R = M.copy()
    R[:, 2] -= M[:, 0]
    return cv.warpAffine(rim.astype("f"), 2 * R, shape[::-1]) > 0.3


def collect(root, seed, train=None, images=None):
    loader = grid_loader(root, train, images)
    if loader is None:
        return None
    paths, load = loader
    normal, val = load("train"), load("val")
    fitted = fit(normal, val, seed)
    if fitted is None:
        return None
    xy, model, net, limit, _ = fitted
    geo = geometry(model)
    if geo is None:
        return None
    healthy = [[], []]
    for group in (normal, val):
        for _, side, value, _ in widths(group, xy, geo, model[0]):
            healthy[side].append(value)
    limits = [0.98 * min(a) if a else 0 for a in healthy]
    records = {}
    for g in GROUPS:
        files = paths(g)
        ims = load(g)
        changes = {}
        for i, side, value, M in widths(ims, xy, geo, model[0]):
            if value >= limits[side]:
                continue
            shape = tuple(2 * n for n in ims[i].shape[:2])
            mask = end_mask(model[0], side, M, shape)
            changes[i] = [side, value, np.zeros_like(mask), mask]
        for i, match in search(ims, xy, model).items():
            if match[0] <= limit:
                continue
            old = predict(ims[i], model, match, net)[-1][1]
            new = clip(ims[i], xy, match[1], old)
            if not np.array_equal(old, new):
                changes[i] = [2, match[0], old, new]
        for i, (side, value, old, new) in changes.items():
            path = files[i]
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
                > 0
                for m in (old, new)
            ]
            records[g + "/" + path.stem] = [
                side,
                value,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limits": [*limits, limit], "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
