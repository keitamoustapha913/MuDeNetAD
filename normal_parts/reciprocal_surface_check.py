"""Desaturate one side of good test photos and measure visible-body recovery."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import reciprocal_footprint as footprint
from . import reciprocal_surface as surface
from .data import load_normals
from .reciprocal import downsample


def grid(photos, axis):
    small = downsample(photos)
    return small.swapaxes(1, 2) if axis else small


def edits(photos, axis):
    for image in photos:
        for j in (0, 1):
            result = image.copy()
            side = surface.halves(result, axis)[j]
            side[:] = cv.cvtColor(side, cv.COLOR_BGR2GRAY)[:, :, None]
            yield result


def evaluate(train, val, photos, axis, width, seed):
    light = footprint.brightness(grid(train, axis))
    cut = footprint.otsu(light)
    changed = list(edits(photos, axis))
    masks = np.concatenate(
        [
            footprint.footprints(a, cut)
            for a in (
                light,
                footprint.brightness(grid(val, axis)),
                footprint.brightness(grid(changed, axis)),
            )
        ]
    )
    results = surface.compare(train, val, changed, masks, axis, width, seed)
    for name, maps in results.items():
        correct = sum(
            surface.halves(mask, axis)[i % 2].any() for i, mask in maps.items()
        )
        print(seed, name, int(correct), len(maps), len(changed), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--vertical", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(
        load_normals(args.root / "train/good"),
        load_normals(args.root / "validation/good"),
        load_normals(args.root / "test/good"),
        args.vertical,
        args.width,
        args.seed,
    )
