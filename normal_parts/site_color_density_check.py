"""Audit color-only warnings before combining them with component predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_color_density import ColorDensity
from .site_inventory_check import metrics


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = ColorDensity.learn(train, validation, seed)
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        group = path.parent.name
        image = read(path)
        truth = (
            np.zeros(image.shape[:2], bool)
            if group == "good"
            else load_mask(root, group, path, image.shape[:2])
        )
        for name, mask in model.options(image).items():
            rows.setdefault(name, []).append(
                (group, int(mask.sum()), int(truth.sum()), int((mask & truth).sum()))
            )
    for name, r in rows.items():
        stats = metrics(r)
        physical = stats["structural_anomalies"]
        print(
            root.name,
            seed,
            name,
            model.limits[name],
            stats["healthy_alarms"],
            sum(g == "logical_anomalies" and p > 0 for g, p, _, _ in r),
            physical["defects"] - physical["misses"],
            physical["pooled"],
            physical["mean"],
            flush=True,
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        total = {}
        for root in args.roots:
            for name, rows in check(root, seed).items():
                total.setdefault(name, []).extend(rows)
        for name, rows in total.items():
            stats = metrics(rows)
            print(
                "Total",
                seed,
                name,
                stats["healthy_alarms"],
                stats["structural_anomalies"],
                flush=True,
            )
