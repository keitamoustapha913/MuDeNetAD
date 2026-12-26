"""Measure how much of a normal image the learned landmark colors claim."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .mass_count import MassCount


class Diagnostic:
    def __init__(self, model, train, val):
        self.model = model
        occupancy = []
        for images in (train, val):
            sizes = np.array([(model.mass.features(im)[1] > 0).sum() for im in images])
            occupancy.append(np.percentile(sizes, [0, 50, 100]).tolist())
        self.limits = {
            "support": int(model.mass.seen.all(0).sum()),
            "occupancy": occupancy,
            "errors": model.errors,
            "limits": model.limits,
        }

    def masks(self, image):
        return self.model.proposals(image)


def fit(train, seed):
    detector = learn_landmarks(train, seed, refine=True)
    rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
    radius = float(getattr(detector, "radius", 3))
    return rows, radius


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    rows, radius = fit(train, seed)
    model = MassCount.learn(train, val, rows, radius, seed)
    record = evaluate_detector(root, Diagnostic(model, train, val))
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
