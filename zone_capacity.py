"""Optimistic Dice limits for whole-zone alarms with bilinear resizing."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask
from normal_parts.data import read
from occupancy_completion import zones


def forced_zones(labels, shape):
    # Index zero is free. Give the oracle each uncertain boundary pixel.
    ids = np.zeros(shape, np.int32)
    for i in np.unique(labels):
        weight = cv.resize((labels == i).astype("f"), shape[::-1])
        ids[weight > 0.51] = i + 1
    return ids


def bound(area, hits, free):
    # Including a group raises Dice iff its precision exceeds half current Dice.
    total = hits.sum() + free
    if not total or (hits > area).any() or (hits < 0).any() or free < 0:
        raise ValueError("Invalid zone totals")
    order = np.argsort(-hits.astype(float) / area.clip(1))
    recovered = free + np.r_[0, hits[order].cumsum()]
    predicted = free + np.r_[0, area[order].cumsum()]
    return float((200 * recovered / (total + predicted)).max())


def measure(root):
    paths = sorted((root / "test").glob("*/*.png"))
    h, w = read(paths[0]).shape[:2]
    grid = zones((round(h / 12), round(w / 12)), 8)
    ids = forced_zones(grid, (h, w))
    area = np.bincount(ids.ravel(), minlength=65)[1:]
    results = {}
    for group in ["logical_anomalies", "structural_anomalies"]:
        rows = {}
        for path in paths:
            if path.parent.name == group:
                truth = load_mask(root, group, path, (h, w))
                counts = np.bincount(ids[truth], minlength=65)
                rows[path.stem] = counts
        results[group] = rows
    results["combined"] = {
        (g, k): v for g, rows in results.items() for k, v in rows.items()
    }
    out = {}
    for group, rows in results.items():
        counts = np.stack(list(rows.values()))
        individual = [bound(area, x[1:], x[0]) for x in counts]
        out[group] = {
            "images": len(rows),
            "truth": int(counts.sum()),
            "pooled": bound(
                np.tile(area, len(rows)), counts[:, 1:].ravel(), counts[:, 0].sum()
            ),
            "mean": float(np.mean(individual)),
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, measure(root)], allow_nan=False), flush=True)
