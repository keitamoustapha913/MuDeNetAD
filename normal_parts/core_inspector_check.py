"""Refit the full inspector, logging eligibility separately from test annotations."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .core_surface import CoreInspector
from .data import load_normals
from .fine_surface_check import evaluate_detector


class Audit:
    def __init__(self, detector):
        self.detector = detector
        self.limits = detector.local.limits
        self.events = []

    def masks(self, image):
        prior = self.detector.prior.predict(image)
        masks, weak, shortage = self.detector.evidence(image, prior)
        self.events.append([weak, shortage])
        if "median" in masks:
            masks["local"] = prior & masks["median"]
        return {"before": prior, "selected": self.detector.predict(image), **masks}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    model = CoreInspector.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    audit = Audit(model)
    data = evaluate_detector(root, audit)
    data["route"] = model.route
    data["events"] = {
        k: v for k, v in zip(data["images"], audit.events, strict=True) if any(v)
    }
    with lzma.open(sys.argv[3], "wt") as stream:
        json.dump(data, stream, allow_nan=False)
