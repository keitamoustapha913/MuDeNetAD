"""Measure how much local color boundaries can improve existing outlines."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .patch_balance_results import read
from .warning_cache import score, verified_masks


def refine(image, mask, width):
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    if mask.sum() < 10 or w * h > image.shape[0] * image.shape[1] * 0.15:
        return mask
    margin = width * 3
    box = np.s_[
        max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin
    ]
    part = mask[box].astype("uint8")
    inner = cv.distanceTransform(part, cv.DIST_L2, 5)
    outer = cv.distanceTransform(1 - part, cv.DIST_L2, 5)
    seeds = np.where(part, cv.GC_PR_FGD, cv.GC_PR_BGD).astype("uint8")
    seeds[inner > min(width, 0.65 * inner.max())] = cv.GC_FGD
    seeds[outer > width] = cv.GC_BGD
    if np.count_nonzero(seeds == cv.GC_BGD) < 10:
        return mask
    cv.setRNGSeed(42)
    cv.grabCut(image[box].copy(), seeds, None, None, None, 3, cv.GC_INIT_WITH_MASK)
    output = mask.copy()
    output[box] = seeds % 2
    return output


def run(root, cache, seed):
    base = read(Path("normal_parts_spatial_tip_live.json.xz"))[seed]
    rows = {}
    for key, image, mask, truth in verified_masks(root, cache, seed, base):
        rows[key] = {}
        if not mask.any():
            continue
        for width in (3, 7, 14):
            changed = refine(image, mask, width)
            if np.array_equal(mask, changed):
                continue
            for name, m in (
                ("both", changed),
                ("shrink", mask & changed),
                ("grow", mask | changed),
            ):
                rows[key][f"{name}_{width}"] = score(m, truth)
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    result = run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    with lzma.open(sys.argv[4], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
