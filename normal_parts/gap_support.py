"""Trim thin continuations of a gap where normal outlines also vary."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals
from .local_depth import LocalDepth, depth
from .outline_distance import OutlineDistance
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def supported(prior, seeds, widths):
    if not seeds.any():
        return {}
    distance = cv.distanceTransform(np.uint8(~seeds), cv.DIST_L2, 5)
    return {str(w): prior & (distance <= w) for w in widths}


def masks(model, image, old, limit):
    gaps = model.masks(image)
    if not gaps["joint"].any() or (old & gaps["grow9"]).sum() < old.sum() / 2:
        return {}
    field = depth(model.outline, image)
    out = {}
    for name, threshold in (
        ("normal", limit),
        ("spread", 2 * model.spread),
        ("unit", 1.0),
    ):
        seeds = gaps["joint"] & old & (field > threshold)
        for width, m in supported(old, seeds, (4, 8, 12, 16)).items():
            out[f"{name}_{width}"] = m
    return out


def run(root, cache):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    model = LocalDepth.learn(OutlineDistance.learn(train, val), train, val)
    limit = np.maximum.reduce([depth(model.outline, im) for im in val])
    records = read(Path("normal_parts_trim_live.json.xz"))
    results = {}
    for s, record in records.items():
        rows = results[s] = {}
        for key, image, old, truth in verified_masks(root, cache, s, record):
            if old.any():
                candidates = masks(model, image, old, limit)
                if candidates:
                    rows[key] = {
                        name: score(part, truth) for name, part in candidates.items()
                    }
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = run(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as f:
        json.dump(data, f, allow_nan=False)
