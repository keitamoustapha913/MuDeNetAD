"""Refit after a quarter turn to test dependence on absolute component coordinates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .detector import Detector


def overlap(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return area / (w * h + r * s - area)


def check(images, reference, seed):
    # The reference boxes are only used to assess the independently fitted model.
    rotated = np.ascontiguousarray(np.rot90(images, k=-1, axes=(1, 2)))
    detector = Detector.fit(rotated, seed)
    recovered = [
        (y, images.shape[1] - x - w, h, w)
        for x, y, w, h in [a.box for a in detector.atlases]
    ]
    return {
        "regions_back_in_original_frame": recovered,
        "best_iou": [
            max((overlap(b, r) for r in recovered), default=0) for b in reference
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    normals = load_normals(args.root / "train/good")
    reference = json.loads(args.report.read_text())
    print(json.dumps(check(normals, reference["regions"], reference["seed"])))
