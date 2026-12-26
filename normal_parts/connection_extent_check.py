"""Evaluate thickness away from the discovered pair and candidate boundaries."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv

from .connection_extent import calibrate, extent, masks
from .data import load_normals, read
from .fine_surface_check import evaluate_detector
from .island_appearance import discover


class Extent:
    def __init__(self, train, val):
        self.layout = discover(train)
        self.limits = {
            name: calibrate(images, self.layout)
            for name, images in (("train", train), ("val", val))
        }

    def masks(self, image):
        return masks(image, self.layout)


if __name__ == "__main__":
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    detector = Extent(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    data = evaluate_detector(root, detector)
    data["depth"] = {
        k: extent(read(root / "test" / (k + ".png")), detector.layout)
        for k in data["images"]
    }
    with lzma.open(sys.argv[2], "wt") as f:
        json.dump(data, f, allow_nan=False)
