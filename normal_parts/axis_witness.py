"""Recheck a paired length warning using the texture along each candidate axis."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .axis_balance import AxisBalance
from .data import load_normals
from .paired_extent import adjust, lengths
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def strip(axis, image, row):
    views, grid = axis.rank.observe(image, row, axis.pose.radius, axis.bounds[0])
    sizes = lengths(axis.endpoint, views[None])[0]
    corrected = adjust(views, grid, np.full(2, axis.expected.min()))
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    start, y, width, h = axis.bounds
    tiles = np.stack(
        [cv.remap(gray, m.astype("f"), None, cv.INTER_LINEAR) for m in corrected]
    )
    zone = tiles[:, y : y + h, start : start + width].astype("f")
    signal = np.abs(np.diff(zone, axis=2))
    features = np.column_stack(
        [
            np.mean(zone, (1, 2)),
            np.mean(signal, (1, 2)),
            np.median(signal, (1, 2)),
            np.median(signal.mean(1), 1),
            np.mean(np.abs(np.diff(zone, axis=1)), (1, 2)),
        ]
    )
    return sizes, features


def learn(train, val, seed):
    detector = learn_landmarks(train, seed, refine=True)
    if detector is None or detector.count != 2:
        return None

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = {
        "radius": getattr(detector, "radius", 3),
        "train": np.stack([locate(im) for im in train]),
        "val": np.stack([locate(im) for im in val]),
    }
    axis = AxisBalance.learn(train, val, rows, seed)
    if axis is None:
        return None

    def collect(images, split):
        return [
            strip(axis, im, row) for im, row in zip(images, rows[split], strict=True)
        ]

    examples = collect(train, "train")
    aligned = np.stack(
        [
            x[np.argsort(s)]
            for s, x in examples
            if abs(np.sort(s) - axis.expected).max() <= axis.tolerance
        ]
    )
    avg = np.median(aligned, 0)
    scale = np.maximum(aligned.std((0, 1)), 0.01)

    def measure(x):
        return (x - (avg[0] + avg[1]) / 2) / scale * ((avg[1] - avg[0]) / scale)

    return axis, locate, measure, collect(val, "val")


def run(root, cache, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    axis, locate, measure, held = learn(train, val, seed)
    old = read(Path("normal_parts_trim_live.json.xz"))[str(seed)]
    changes = {}
    for key, image, prior, truth in verified_masks(root, cache, str(seed), old):
        if not prior.any():
            continue
        row = locate(image)
        masks = axis.masks(image, row)
        ranked = masks["ranked"]
        shared = int((prior & ranked).sum())
        if not shared:
            continue
        sizes, x = strip(axis, image, row)
        changes[key] = {
            "shared": shared,
            "ranked": score(ranked, truth),
            "fixed": score(masks["fixed"], truth),
            "adjusted": score(masks["adjusted"], truth),
            "sizes": sizes.tolist(),
            "features": measure(x).tolist(),
        }
    return {
        "changes": changes,
        "expected": axis.expected.tolist(),
        "tolerance": axis.tolerance,
        "held": [measure(x).tolist() for _, x in held],
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
