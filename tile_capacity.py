"""Measure exact oracle Dice for independent nonoverlapping pixel tiles."""

import json
import sys
from pathlib import Path

import numpy as np

from localization_metrics import load_mask
from normal_parts.data import read
from zone_capacity import bound


def counts(y, x, shape, width):
    h, w = shape
    cols = (w + width - 1) // width
    ids, hits = np.unique((y // width) * cols + x // width, return_counts=True)
    top, left = np.divmod(ids, cols)
    area = np.minimum(width, h - top * width) * np.minimum(width, w - left * width)
    return area, hits


def measure(root):
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    out = {}
    for group in ("logical_anomalies", "structural_anomalies"):
        samples = {width: [] for width in (12, 6, 3)}
        for path in paths:
            if path.parent.name == group:
                y, x = np.nonzero(load_mask(root, group, path, shape))
                for width, rows in samples.items():
                    rows.append(counts(y, x, shape, width))
        out[group] = {}
        for width, rows in samples.items():
            area, hits = map(np.concatenate, zip(*rows, strict=True))
            out[group][width] = {
                "images": len(rows),
                "truth": int(hits.sum()),
                "pooled": bound(area, hits, 0),
                "mean": float(np.mean([bound(a, b, 0) for a, b in rows])),
            }
    return out


if __name__ == "__main__":
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, measure(root)], allow_nan=False), flush=True)
