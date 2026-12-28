"""Stress-test edge localization on intact validation parts with artificial cuts."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .reciprocal_context_check import load_normals
from .reciprocal_notch import compare
from .reciprocal_tilt import color_cut, support_mask


def cuts(val, axis, cut, width, fraction):
    for raw in val:
        im = raw.swapaxes(0, 1) if axis else raw
        for side in (im, im[:, ::-1]):
            mask = support_mask(side, cut, width)
            y, x = np.where(mask)
            if not len(y):
                continue
            middle = (int(y.max()) + int(y.min())) // 2
            height = max(1, round((np.ptp(y) + 1) * fraction))
            start = middle - height // 2
            left = int(x.min() + round(np.ptp(x) / 4))
            truth = np.zeros(side.shape[:2], bool)
            truth[start : start + height, left : x.max() + 1] = True
            damaged = side.copy()
            damaged[truth] = 0
            yield (damaged.swapaxes(0, 1), truth.T) if axis else (damaged, truth)


def evaluate(train, val, axis, width):
    cut = color_cut(train)
    cases = [list(cuts(val, axis, cut, width, f)) for f in (1 / 16, 1 / 8, 1 / 4)]
    if not cases[0]:
        return
    images, targets = zip(*(item for group in cases for item in group))
    for seed in (42, 7, 13):
        changes = compare(train, val, images, axis, width, [False] * len(images), seed)
        for label, maps in changes.items():
            scores = np.zeros(len(images))
            for i, mask in maps.items():
                scores[i] = (
                    2 * (mask & targets[i]).sum() / (mask.sum() + targets[i].sum())
                )
            for divisor, values in zip((16, 8, 4), np.split(scores, 3), strict=True):
                print(
                    seed,
                    label,
                    divisor,
                    len(values),
                    np.count_nonzero(values),
                    round(values.mean(), 5),
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--width",
        type=float,
        required=True,
        help="Trace width estimated by the spatial experiment",
    )
    parser.add_argument("--vertical", action="store_true")
    args = parser.parse_args()
    evaluate(
        load_normals(args.root / "train/good"),
        load_normals(args.root / "validation/good"),
        args.vertical,
        args.width,
    )
