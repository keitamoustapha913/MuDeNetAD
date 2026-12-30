"""Localize widespread material changes by learning visibility across appearance groups."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .material_residual import center
from .role_vacancy_check import GROUPS
from .variant_detail import references, variant_loader
from .variant_positions import highpass, peak


def regions(layout, shape):
    a, b, c, d, mid, h, _ = layout
    scale = shape[0] / 96

    def segment(start, stop, lo, hi):
        return np.s_[
            round((start + lo * (stop - start)) * scale) : round(
                (start + hi * (stop - start)) * scale
            ),
            round((mid - h) * scale) : round((mid + h) * scale),
        ]

    return segment(a, b, 0.12, 0.36), segment(a, b, 0.5, 0.8), segment(c, d, 0.3, 0.75)


def widths(means):
    # Reuse the variance threshold from the thumbnail discovery step.
    visible = means.var(0).sum(2) > 0.005 * 255**2
    x = np.arange(visible.shape[1])
    left = np.where(visible, x, len(x)).min(1)
    right = np.where(visible, x, -1).max(1)
    return np.maximum(0, right - left + 1)


def distance(colors, mean, sd):
    delta = (colors[:, None] - mean) / (sd + 4)
    return np.sqrt(np.mean(delta**2, 3)).min(1)


def fit(train, val, ids, layout):
    refs = references(train, ids, layout)
    if refs is None:
        return None
    _, _, _, _, upper, _, frame, second, lower = refs
    slices = regions(layout, train.shape[1:])

    def sample(batch):
        return np.stack([batch[:, ys, xs].mean((1, 2)) for ys, xs in slices], 1)

    colors = sample(train)
    groups = np.unique(ids)
    mean = np.stack([colors[ids == j].mean(0) for j in groups])
    sd = np.stack([colors[ids == j].std(0) for j in groups])
    limits = distance(np.concatenate([colors, sample(val)]), mean, sd).max(0)
    chroma = float(np.ptp(mean[:, 1], axis=1).min() * 0.5)
    a, b, _, d, _, _, end = layout
    scale = train.shape[1] / 96
    first, last = round(0.8 * b * scale), round(d * scale)
    aligned = np.stack([center(im, first, last)[0] for im in train])
    means = np.stack([aligned[ids == j].mean(0) for j in groups])
    width = widths(means)
    y, x = np.indices(train.shape[1:3])
    height = (y >= round((a - 1) * scale)) & (y < round(end * scale))

    def infer(im):
        color = sample(im[None])
        dist = distance(color, mean, sd)[0]
        if not (dist > limits).all() or np.ptp(color[0, 1]) <= chroma:
            return None
        _, dx = center(im, first, last)
        solid = height & (abs(x + 0.5 - im.shape[1] // 2 - dx) < width[:, None] / 2)
        visible = solid.copy()
        high = highpass(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
        for template, (left, right, top, bottom) in [(frame, upper), (second, lower)]:
            u, v, _ = peak(high, template)
            visible[
                max(0, v + top) : v + bottom + 1, max(0, u + left) : u + right + 1
            ] = False
        return (
            dist.tolist(),
            float(np.ptp(color[0, 1])),
            solid.astype("B"),
            visible.astype("B"),
        )

    return infer, limits.tolist(), chroma


def collect(root, seed, train_images=None, images=None):
    loader = variant_loader(root, seed, train_images, images)
    if loader is None:
        return None
    paths, load, ids, turns, layout = loader
    fitted = fit(load("train"), load("val"), ids, layout)
    if fitted is None:
        return None
    infer, limits, chroma = fitted
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = infer(im)
            if result is None:
                continue
            dist, contrast, *opts = result
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(
                    np.rot90(m, -turns), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                dist,
                contrast,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limits": limits, "chroma": chroma, "images": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)

    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
