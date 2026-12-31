"""Measure detail inside learned islands over increasingly broad neighborhoods."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import native_surface as native
from .change_regions import select
from .data import load_normals, read
from .logical_scan_check import count

WINDOWS = (1, 5, 11)


def maps(field, mask):
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    inside = cv.resize(
        mask[y : y + h, x : x + w].astype("f"),
        field.shape[::-1],
        interpolation=cv.INTER_AREA,
    )
    for k in WINDOWS:
        weight = cv.blur(inside, (k, k))
        smoothed = cv.blur(field * inside, (k, k)) / np.maximum(weight, 1e-6)
        yield np.where(inside >= 0.5, smoothed, 0.0)


def responses(models, mask, descriptors):
    return [
        list(maps(native.fields(net, desc)[index], mask))
        for (net, index), desc in zip(models, descriptors, strict=True)
    ]


def train_pair(high, low, mask, seed):
    models = [(native.fit(data, seed), i) for data, i in ((high, 1), (low, 2))]
    cal = [
        native.blemish.peaks(f)
        for p in sorted(high)
        if p.parts[0] == "validation"
        for f in responses(models, mask, [high[p], low[p]])
    ]
    limits = np.array(cal).reshape(-1, 2, len(WINDOWS)).max(0)
    return models, limits


def candidates(pair, limits, mask):
    for i, (high, low) in enumerate(zip(*pair, strict=True)):
        if high.max() <= limits[0, i] or low.max() <= limits[1, i]:
            yield None
        else:
            yield native.consensus(
                native.outline(high, mask), native.outline(low, mask)
            )


def prefer_wide(peaks, limits):
    return any(z[0] > limit[0] for z, limit in zip(peaks, limits, strict=True))


def fit(high, low, mask, seed):
    models, limits = train_pair(high, low, mask, seed)
    full = [
        (net, native.calibrate(net, data)[idx], idx)
        for (net, idx), data in zip(models, (high, low), strict=True)
    ]

    def inspect(descriptors, prior):
        if prior.any():
            return prior
        pair = responses(models, mask, descriptors)
        tight, wide, _ = candidates(pair, limits, mask)
        if wide is not None and prefer_wide(
            [native.blemish.peaks(f) for f in pair], limits
        ):
            return wide
        rectangle = native.inspect(full, mask, descriptors, prior)
        if rectangle.any() or tight is None:
            return rectangle
        return tight

    return inspect


def learn(root, archives, seed):
    """Fit from healthy views. The input mask precedes both older surface stages."""
    mask = select(load_normals(root / "train/good"))
    if mask is None:
        return lambda original, reduced, prior: prior
    paths = {
        p.relative_to(root)
        for f in ("train/good", "validation/good")
        for p in (root / f).glob("*.png")
    }
    high = native.originals(root, archives, paths, mask)
    low = {p: native.describe(read(root / p), mask) for p in sorted(paths)}
    inspect = fit(high, low, mask, seed)

    def predict(original, reduced, prior):
        if prior.any():
            return prior
        return inspect([native.describe(im, mask) for im in (original, reduced)], prior)

    return predict


def evaluate(root, high, low, mask, seed):
    models, limits = train_pair(high, low, mask, seed)
    images = {}
    for p in sorted(high):
        if p.parts[0] != "test":
            continue
        pair = responses(models, mask, [high[p], low[p]])
        predictions = list(candidates(pair, limits, mask))
        if not any(m is not None for m in predictions):
            continue
        group = p.parent.name
        truth = (
            np.zeros_like(mask, bool)
            if group == "good"
            else load_mask(root, group, root / p, mask.shape)
        )
        options = [count(m, truth)[1:] if m is not None else None for m in predictions]
        images[group + "/" + p.stem] = [
            int(truth.sum()),
            [native.blemish.peaks(f) for f in pair],
            options,
        ]
    return {"limits": limits.tolist(), "images": images}


def collect(root, archives):
    mask = select(load_normals(root / "train/good"))
    if mask is None:
        return None
    folders = ["train/good", "validation/good", *("test/" + g for g in native.GROUPS)]
    paths = {p.relative_to(root) for f in folders for p in (root / f).glob("*.png")}
    high = native.originals(root, archives, paths, mask)
    low = {p: native.describe(read(root / p), mask) for p in sorted(paths)}
    return {str(s): evaluate(root, high, low, mask, s) for s in (42, 7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--archives", type=Path, default=Path(".."))
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r, args.archives) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
