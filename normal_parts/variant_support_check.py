"""Measure group separation without fitting a detector or reading test images."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals
from .discovery import appearance_modes
from .variant_residual import spatial_support


def run(root, seed):
    train = load_normals(root / "train/good")
    labels = appearance_modes(train, seed)
    return {
        "counts": np.bincount(labels).tolist(),
        "support": int(spatial_support(train, labels).sum()),
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    for folder in sys.argv[2:]:
        root = Path(folder)
        for seed in (42, 7):
            (Path(sys.argv[1]) / f"{seed}-{root.name}-support.json").write_text(
                json.dumps(run(root, seed))
            )
