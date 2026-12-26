"""Measure spatial agreement between silhouette loss and learned background."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .background_intrusion import Intrusion
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .local_depth import LocalDepth
from .outline_distance import OutlineDistance


class SpatialIntrusion:
    def __init__(self, depth, background):
        self.depth = depth
        self.background = background
        self.limits = {"depth": depth.limits, "background": background.limits}

    def masks(self, image):
        gap = self.depth.masks(image)["grow9"]
        patch = self.background.masks(image).get("1_9")
        result = {"gap": gap}
        if patch is not None:
            result.update(patch=patch, common=gap & patch, union=gap | patch)
        return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    depth = LocalDepth.learn(OutlineDistance.learn(train, val), train, val)
    data = {}
    for seed in (42, 7):
        model = SpatialIntrusion(depth, Intrusion.learn(train, val, seed, compact=True))
        data[str(seed)] = evaluate_detector(root, model)
    with lzma.open(sys.argv[2], "wt") as f:
        json.dump(data, f, allow_nan=False)
