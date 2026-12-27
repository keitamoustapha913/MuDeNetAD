"""Probe the matching threshold with small color changes on good validation grids."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .bag_shift import match
from .data import read
from .five_product_audit import COUNTS
from .grid_context import describe


def perturb(x):
    # A multiplicative change affects a channel's mean and standard deviation equally.
    gains = np.array([[1, 1, 1], [1.02] * 3, [1.02, 1.02, 1], [1, 1, 1.02]], dtype="f")
    return np.concatenate([x * np.tile(g, 2) for g in gains])


def probe(root):
    paths = sorted(root.glob("train/good/*.png"))[:-160]
    ref = np.stack([describe(read(p)) for p in paths])
    normal = np.stack(
        [describe(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    )
    query = perturb(normal)
    results = {}
    for mode in ("raw", "center", "balance", "gray", "pca95", "pca99"):
        scores = match(ref, query, mode)[0].reshape(4, len(normal))
        results[mode] = {
            "n": len(normal),
            "threshold": float(scores[0].max()),
            "alarms": (scores[1:] > scores[0].max()).sum(1).tolist(),
            "ratio": np.median(scores[1:] / scores[0], axis=1).tolist(),
        }
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    result = {}
    for root in roots:
        result[root.name] = probe(root)
        print(
            root.name,
            {k: v["alarms"] for k, v in result[root.name].items()},
            flush=True,
        )
    Path("normal_parts_bag_gain.json").write_text(json.dumps(result, allow_nan=False))
