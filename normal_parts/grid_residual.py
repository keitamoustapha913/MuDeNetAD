"""Separate an extra object from a normal component of similar color."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .grid_fragment import grid_loader, normal_grid
from .grid_instances import GROUPS, count, read, sections


def color_model(bank, body):
    """Learn channel order and contrast on the aligned median foreground."""
    pixels = np.median(bank, axis=0)[body].astype("f")
    order = np.argsort(np.median(pixels, axis=0))
    diffs = pixels[:, order[1:]] - pixels[:, order[:1]]
    return order, np.maximum(np.median(diffs, axis=0), 1)


def contrast(im, color):
    order, scale = color
    a = im.astype("f")
    return ((a[..., order[1:]] - a[..., order[:1]]) / scale).min(axis=-1)


def solidity(res):
    contours = cv.findContours(res.astype("B"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[
        0
    ]
    if not contours:
        return 0.0
    cnt = max(contours, key=cv.contourArea)
    hull = cv.contourArea(cv.convexHull(cnt))
    return cv.contourArea(cnt) / hull if hull else 0.0


def calibrate(groups, xy, color):
    areas = []
    upper = 0
    for ims in groups:
        for im in ims:
            body = contrast(im, color) > 0.5
            for l, t, r, b in sections(im, xy)[0]:
                v = body[t:b, l:r]
                areas.append(v.sum())
                upper = max(upper, solidity(v))
    return float(np.median(areas)), float(upper)


def subtract(crop, views, color):
    d = contrast(crop, color) > 0.5
    z = np.ptp(crop, 2).astype("f") * d
    padded = cv.copyMakeBorder(z, 16, 16, 16, 16, cv.BORDER_CONSTANT)
    a = np.clip((crop[:, :, color[0][-1]].astype("f") - 34) / 46, 0, 1) * ~d
    extension = cv.copyMakeBorder(a, 24, 24, 24, 24, cv.BORDER_CONSTANT)
    best = -np.inf
    for _, _, _, template, tip, _ in views:
        border = (cv.dilate(template, np.ones((5, 5), "B")) > 0.01) & (template < 0.01)
        score = cv.matchTemplate(
            padded, template - 0.055 * border.astype("f"), cv.TM_CCORR
        )
        tail = cv.matchTemplate(extension, tip, cv.TM_CCORR)
        _, peak, _, (x, y) = cv.minMaxLoc(score + 1800 * tail)
        if peak > best:
            best = peak
            mask = np.zeros_like(padded)
            mask[y : y + 33, x : x + 33] = template
    free = cv.dilate(mask[16:-16, 16:-16], np.ones((3, 3), "B")) < 0.01
    return d & free, free


def grow(crop, res, free, color):
    low = (contrast(crop, color) > 0.25) & free
    _, L = cv.connectedComponents(low.astype("B"))
    return np.isin(L, np.unique(L[res & low])) & low


def predict(im, xy, views, area, limit, color):
    cells = sections(im, xy)[0]
    body = contrast(im, color) > 0.5
    counts = np.array([body[t:b, l:r].sum() for l, t, r, b in cells])
    if (
        area <= 0
        or counts.min() < 0.65 * area
        or counts.max() > 2.5 * area
        or (counts > 1.5 * area).sum() != 1
    ):
        return None
    l, t, r, b = cells[counts.argmax()]
    crop = im[t:b, l:r]
    residual, free = subtract(crop, views, color)
    score = round(solidity(residual), 6)
    if score <= limit or residual.sum() < area * 0.5:
        return None
    grown = grow(crop, residual, free, color)
    masks = []
    for patch in (residual, grown):
        full = np.zeros(body.shape, "B")
        full[t:b, l:r] = patch
        masks.append(full)
    return score, masks


def collect(root, train=None, images=None):
    loader = grid_loader(root, train, images)
    if loader is None:
        return None
    paths, load = loader
    normal = load("train")
    grid = normal_grid(normal)
    if grid is None:
        return None
    xy, bank, model = grid
    color = color_model(bank, model[0])
    views = [d for d in model[2] if not d[0]]
    area, limit = calibrate((normal, load("val")), xy, color)
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = predict(im, xy, views, area, limit, color)
            if result is None:
                continue
            score, opts = result
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                score,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {
        "order": color[0].tolist(),
        "scale": color[1].tolist(),
        "limit": limit,
        "area": area,
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
