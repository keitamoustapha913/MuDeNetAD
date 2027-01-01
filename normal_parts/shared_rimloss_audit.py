"""Measure standalone background alarms before and after shift rejection."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .shared_rimloss import Footprint, background, distance


def audit(root):
    images = [read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]]
    valid = [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
    model = Footprint.learn(images, valid)
    if model is None:
        print("No stable backdrop")
        return
    for kind in ("good", "logical_anomalies", "structural_anomalies"):
        counts = np.zeros((4, 4), dtype=int)
        for path in sorted((root / "test" / kind).glob("*.png")):
            image = read(path)
            raw = background(image, model.center, model.radius) & (model.depth > 0)
            masks = [raw, distance(raw) > model.limit, *model.options(image)]
            truth = (
                load_mask(root, kind, path, image.shape[:2])
                if kind != "good"
                else np.zeros(raw.shape, bool)
            )
            for row, mask in zip(counts, masks, strict=True):
                hit = mask & truth
                row += [mask.any(), hit.any(), mask.sum(), hit.sum()]
        for name, row in zip(
            ("raw", "thick", "patch", "expanded"), counts, strict=True
        ):
            print(kind, name, *row)


if __name__ == "__main__":
    cv.setNumThreads(1)
    audit(Path(sys.argv[1]))
