"""Grow a warning only where the proposed extension ends within its search band."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .outline_edges import refine
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def enclosed(mask, candidate, width):
    dist = cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 5)
    n, labels = cv.connectedComponents(np.uint8(candidate & ~mask))
    keep = np.ones(n, bool)
    keep[0] = False
    keep[labels[dist >= width - 1]] = False
    return mask | keep[labels]


def run(root, cache, seed):
    base = read(Path("normal_parts_spatial_tip_live.json.xz"))[seed]
    earlier = read(Path("normal_parts_outline_edges.json.xz"))[seed]
    rows = {}
    for key, image, mask, truth in verified_masks(root, cache, seed, base):
        rows[key] = {}
        if not mask.any():
            continue
        proposals = {}
        for width in (3, 7, 14):
            changed = refine(image, mask, width)
            expected = earlier[key].get(f"grow_{width}", base["images"][key])
            if score(mask | changed, truth) != expected:
                raise ValueError(f"Different growth at {key}")
            proposals[width] = enclosed(mask, changed, width)
            rows[key][f"closed_{width}"] = score(proposals[width], truth)
        for w in (3, 7):
            rows[key][f"confirmed_{w}"] = score(proposals[w] & proposals[14], truth)
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    result = run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    with lzma.open(sys.argv[4], "xt") as stream:
        json.dump(result, stream, allow_nan=False)
