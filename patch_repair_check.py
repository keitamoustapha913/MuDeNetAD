"""Measure standalone scores using only healthy images for training and calibration."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from masked_excess import grow
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import report
from normal_parts.warning_cache import score
from patch_repair import Inspector


class Calibrated:
    def __init__(self, net, valid):
        self.net = net
        rows = [net.maps(im) for im in valid]
        self.limits = {
            k: np.quantile(np.stack([r[k] for r in rows]), [0.95, 1]).tolist()
            for k in rows[0]
        }

    def predict(self, image):
        for k, raw in self.net.maps(image).items():
            low, high = self.limits[k]
            field = cv.resize(raw, image.shape[1::-1])
            yield k, grow(field, high, low)


def check(root, seed, transform=None):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    fitted = Inspector(train, seed)
    net = Calibrated(transform(fitted, train) if transform else fitted, valid)
    rows = {k: {} for k in net.limits}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        masks = dict(net.predict(image))
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for k, m in masks.items():
            rows[k][path.parent.name + "/" + path.stem] = score(m, truth)
    keys = (
        "count",
        "actual_pixels",
        "correct_pixels",
        "predicted_pixels",
        "overlap",
        "healthy",
        "healthy_alarms",
        "mean",
    )
    summary = {
        k: {
            g: [stats[f] for f in keys]
            for g, stats in report({root.name: table})["all"].items()
        }
        for k, table in rows.items()
    }
    return [root.name, seed, len(train), len(valid), net.limits, summary]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        print(
            json.dumps(
                check(Path(sys.argv[1]), seed), allow_nan=False, separators=(",", ":")
            ),
            flush=True,
        )
