"""Find dense weak color and project normal shapes onto unfamiliar materials."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .grid_fragment import grid_loader, normal_grid
from .grid_instances import GROUPS, count, read, sections
from .grid_residual import color_model, contrast


def signals(im, color):
    order, _ = color
    low, mid, high = im.astype("f")[:, :, order].transpose(2, 0, 1)
    v = contrast(im, color)
    dist = cv.distanceTransform((v < 0.5).astype("B"), cv.DIST_L2, 5)
    unusual = (((low - high > 10) & (mid - high > 7)) | (low > 165)) & (dist > 1.5)
    ordinary = cv.dilate((v > 0.5).astype("B"), np.ones((5, 5), "B")) > 0
    weak = (v > 0.095) & (high > 45) & (low < 100) & ~ordinary
    density = cv.boxFilter(weak.astype("f"), -1, (5, 5), normalize=False) ** 2 * weak
    return unusual, density


def strongest(im, xy, color):
    cells = sections(im, xy)[0]
    unusual, density = signals(im, color)

    def winner(z, m):
        scores = [z[t + m : b - m, l + m : r - m].sum() for l, t, r, b in cells]
        k = np.argmax(scores)
        return int(scores[k]), cells[k]

    return winner(unusual, 4), winner(density, 3), unusual, density


def project(p, views, color):
    v = contrast(p, color)
    bg = np.median(p.reshape(-1, 3), 0)
    z = np.max(abs(p.astype("f") - bg), 2)
    dist = cv.distanceTransform((v < 0.5).astype("B"), cv.DIST_L2, 5)
    y, x = np.indices(v.shape)
    f = np.minimum(np.minimum(x, y), np.minimum(v.shape[0] - 1 - y, v.shape[1] - 1 - x))
    visible = np.clip((z - 7) / 10, 0, 1).astype("f") * (dist > 1.5) * (f >= 2)
    fg = 0.5 * visible + 0.5 * signals(p, color)[0] * (f >= 2)
    pad = cv.copyMakeBorder(fg.astype("f"), 16, 16, 16, 16, cv.BORDER_CONSTANT)
    a = cv.copyMakeBorder(visible, 24, 24, 24, 24, cv.BORDER_CONSTANT)
    best = -np.inf
    for _, _, _, template, tip, M in views:
        border = (cv.dilate(template, np.ones((5, 5), "B")) > 0.01) & (template < 0.01)
        score = cv.matchTemplate(pad, template - 0.04 * border.astype("f"), cv.TM_CCORR)
        tail = cv.matchTemplate(a, tip, cv.TM_CCORR)
        _, peak, _, (x, y) = cv.minMaxLoc(score + 4 * tail)
        if peak > best:
            best = peak
            R = M.copy()
            R[:, 2] += np.array([x, y]) - 24
    return R


def elongated(crop, weights, color):
    v = contrast(crop, color)
    weights = weights.copy()
    weights[:3] = weights[-3:] = 0
    weights[:, :3] = weights[:, -3:] = 0
    y, x = np.indices(v.shape)
    p = np.column_stack([x.ravel(), y.ravel()])
    if np.count_nonzero(weights) < 2:
        return weights > 0
    center = np.average(p, axis=0, weights=weights.ravel())
    axes = np.linalg.eigh(np.cov(p.T, aweights=weights.ravel()))[1]
    a, d = ((p - center) @ axes).T.reshape(2, *x.shape)
    roi = (x >= 2) & (x < v.shape[1] - 2) & (y >= 2) & (y < v.shape[0] - 2)
    fg = (v > 0.04) & (v < 0.87) & roi & (abs(a) < 4.5) & (abs(d) < 23)
    fg &= ~(cv.dilate((v > 0.86).astype("B"), np.ones((3, 3), "B")) > 0)
    return cv.morphologyEx(fg.astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B")) > 0


def predict(im, xy, color, model, limits):
    first, second, unusual, density = strongest(im, xy, color)
    size = (im.shape[1] * 2, im.shape[0] * 2)

    def embed(patch):
        out = np.zeros(im.shape[:2], "B")
        out[t:b, l:r] = patch
        return cv.resize(out, size, interpolation=cv.INTER_NEAREST) > 0

    if first[0] > limits[0]:
        peak, (l, t, r, b) = first
        views = [d for d in model[2] if not d[0]]
        R = project(im[t:b, l:r], views, color)
        R[:, 2] += [l, t]
        expected = cv.warpAffine((model[0] | model[1]).astype("f"), 2 * R, size) > 0.3
        return "shape", peak, [embed(unusual[t:b, l:r]), expected]
    if second[0] > limits[1]:
        peak, (l, t, r, b) = second
        weights = density[t:b, l:r]
        mask = elongated(im[t:b, l:r], weights, color)
        return "density", peak, [embed(weights > 0), embed(mask)]
    return None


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

    healthy = [
        strongest(im, xy, color)[:2] for group in (normal, load("val")) for im in group
    ]
    limits = [
        max(0.4 * int(model[0].sum()), max(a[0] for a, _ in healthy)),
        1.25 * max(b[0] for _, b in healthy),
    ]
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = predict(im, xy, color, model, limits)
            if result is None:
                continue
            kind, peak, opts = result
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
            records[g + "/" + path.stem] = [
                kind,
                peak,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limits": limits, "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
