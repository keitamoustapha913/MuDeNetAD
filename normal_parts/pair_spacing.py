"""Check unusually separated rows and detached material beside complete links."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .logical_scan_check import count
from .paired_instances import rectangles
from .paired_links import GROUPS, orientation, read, thumbnail
from .repeated_subparts import align, layout, profiles

METHODS = ("spacing", "fragment", "combined")


def spacing(view, params, limit):
    z = profiles(view, params)
    if z is None:
        return 0
    s = view[0]
    pitch, _, _lo, hi = params
    start = hi - 1 - round(pitch * 1.2)
    active = np.flatnonzero(s[:, start : hi - 6].mean(1) > limit)
    if len(active) < 0.8 * len(z) * pitch:
        return 0
    return int(np.diff(active).max(initial=0))


def fragment(im, boxes):
    x0, x1 = [round(b[0][0]) for b in boxes]
    radius = max(min(b[1]) for b in boxes) / 2
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(np.ptp(im, 2) > 60))
    if not any(x <= x0 and x + w >= x1 for x, y, w, h, n in stats[1:]):
        return None
    ids = [
        k
        for k, (x, y, w, h, n) in enumerate(stats[1:], 1)
        if x > x0 + radius and x + w < x1 - radius
    ]
    if not ids:
        return None
    k = max(ids, key=lambda i: stats[i, 4])
    return labels == k


def observations(im, cut, params, limit):
    boxes = rectangles(im, cut)
    if len(boxes) != 2:
        return None
    gaps = [spacing(align(im, b, j), params, limit) for j, b in enumerate(boxes)]
    return boxes, gaps, fragment(im, boxes)


def localize(obs, limits):
    if obs is None:
        return None
    boxes, gaps, extra = obs
    size = 0 if extra is None else int(extra.sum())
    if max(gaps) > limits[0]:
        mask = np.zeros((320, 640), "B")
        (x, y), (w, h), ang = boxes[np.argmax(gaps)]
        corners = cv.boxPoints(((x * 2 + 0.5, y * 2 + 0.5), (w * 2, h * 2), ang))
        cv.fillConvexPoly(mask, corners.round().astype("i"), 1)
        return [max(gaps), size], mask
    if size > limits[1]:
        return [max(gaps), size], np.uint8(extra.repeat(2, 0).repeat(2, 1))
    return None


def fit_normal(normals, validation):
    cut = float(np.percentile(normals.max(-1), 40))

    def parts(im):
        boxes = rectangles(im, cut)
        return [align(im, b, j) for j, b in enumerate(boxes)] if len(boxes) == 2 else []

    train_views = [v for im in normals for v in parts(im)]
    if not train_views:
        return None
    params = layout(train_views)
    if params is None:
        return None

    readings = [v for view in train_views if (v := profiles(view, params)) is not None]
    if not readings:
        return None
    limit = 0.9 * float(min(z[:, z.shape[1] // 2 :].mean(1).min() for z in readings))
    limits = [0, 20]
    for batch in (normals, validation):
        for im in batch:
            obs = observations(im, cut, params, limit)
            if obs is None:
                continue
            _, gaps, extra = obs
            limits[0] = max(limits[0], max(gaps))
            if extra is not None:
                limits[1] = max(limits[1], int(extra.sum()))
    return cut, params, limit, limits


def collect(root, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    found = orientation(train)
    if found is None:
        return None
    turn, _rate = found

    def load(g):
        if images is not None:
            return images[g]
        return np.stack(
            [
                cv.resize(
                    np.rot90(read(path), turn), (320, 160), interpolation=cv.INTER_AREA
                )
                for path in paths(g)
            ]
        )

    learned = fit_normal(load("train"), load("val"))
    if learned is None:
        return None
    cut, params, limit, limits = learned
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = localize(observations(im, cut, params, limit), limits)
            if result is None:
                continue
            values, m = result
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            mask = (
                cv.resize(
                    np.rot90(m, -turn), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            records[g + "/" + path.stem] = [values, *count(mask, truth)]
    return {"limit": limit, "layout": params, "limits": limits, "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
