"""Measure sensitivity to displaced texture on good test crops."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import reciprocal_footprint as footprint
from . import reciprocal_gap as gap
from .data import load_normals
from .reciprocal_surface_check import grid


def rotated(image, size, shift=False):
    """Rotate or shift a square without changing its color histogram."""
    h, w = image.shape[:2]
    if min(h, w) < size:
        raise ValueError("crop smaller than requested edit")
    y, x = (h - size) // 2, (w - size) // 2
    patch = np.s_[y : y + size, x : x + size]
    result = image.copy()
    result[patch] = (
        np.roll(image[patch], size // 2, axis=1) if shift else np.rot90(image[patch])
    )
    target = np.zeros((h, w), bool)
    target[patch] = True
    return result, target


def evaluate(train, val, good, axis, seed):
    cut = footprint.otsu(footprint.brightness(grid(train, axis)))

    def crops(group):
        masks = footprint.footprints(footprint.brightness(grid(group, axis)), cut)
        result = []
        for raw, mask in zip(group, masks, strict=True):
            part = gap.crop(raw, mask, axis)
            if part is None or min(part[2].shape[:2]) < 32:
                raise ValueError(
                    "This check requires two separated parts with a gap of at least 32 samples on each axis"
                )
            result.append(part[2])
        return result

    images, calibration, test = map(crops, (train, val, good))
    for name in ("plain", "normalized", "mixed"):
        net = gap.fit(images, seed, name != "plain", mixed=name == "mixed")
        limit = max(gap.scores(net, a)[1].max() for a in images + calibration)
        alarms = sum(gap.outline(*gap.scores(net, a), limit) is not None for a in test)
        print(seed, name, "intact", alarms, len(test), flush=True)
        for size, shift in ((8, False), (16, False), (8, True), (16, True)):
            dice = []
            for image in test:
                changed, target = rotated(image, size, shift)
                pred = gap.outline(*gap.scores(net, changed), limit)
                dice.append(
                    0
                    if pred is None
                    else 2 * (pred & target).sum() / (pred.sum() + target.sum())
                )
            print(
                seed,
                name,
                "shift" if shift else "rotate",
                size,
                np.count_nonzero(dice),
                round(np.mean(dice), 5),
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--vertical", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(
        load_normals(args.root / "train/good"),
        load_normals(args.root / "validation/good"),
        load_normals(args.root / "test/good"),
        args.vertical,
        args.seed,
    )
