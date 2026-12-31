"""Compare context and site-only scores at the same candidate peaks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from local_outline import LocalOutline, outline
from normal_parts.data import read
from patch_context import PatchContext, reduce_image, validation_peaks


def check(root):
    train = []

    def training():
        for path in sorted((root / "train/good").glob("*.png")):
            image = read(path)
            train.append(reduce_image(image))
            yield image

    valid = [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
    detector = LocalOutline(training(), valid)
    fields = np.stack([detector.field(im) for im in valid])
    peaks = validation_peaks(fields)
    calibration = [(reduce_image(im), p) for im, p in zip(valid, peaks, strict=True)]
    candidates = {}
    areas = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        q = detector.field(im)
        area = int(outline(q, detector.scale, detector.limit, im.shape[:2]).sum())
        key = path.parent.name + "/" + path.stem
        areas[key] = area
        if area:
            peak = np.unravel_index((q / detector.scale).argmax(), q.shape)
            candidates[key] = (reduce_image(im), peak)
    bank = np.stack(train)
    rows = {}
    for seed in [42, 7]:
        for context in [False, True]:
            model = PatchContext(bank, seed, context)
            rows[f"{seed}_{int(context)}"] = {
                "valid": [model.score(*item) for item in calibration],
                "test": {k: model.score(*item) for k, item in candidates.items()},
            }
    return {"areas": areas, "scores": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
