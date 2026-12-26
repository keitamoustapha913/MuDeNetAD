"""Evaluate hidden landmark direction and its effect on double-ended warnings."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .free_end import pairs
from .orphan_body import project
from .separate_body import SeparateBody
from .tip_memory import TipMemory, similarities


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = np.stack([locate(im) for im in train])
    held = np.stack([locate(im) for im in val])
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    body = SeparateBody.learn(train, val, rows, held, radius, seed)
    model = TipMemory.learn(train, rows, body)
    validation = [
        int(np.argmax(similarities(model.reference, p)) == 1)
        for p in pairs(val, held, body)
    ]
    result = {"limits": model.limits, "validation": validation, "images": {}}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            row = locate(image)
            if row[-2, 2] >= held[:, -2, 2].min():
                continue
            area, ends = body.inspect(image, row)
            if area <= (body.low + body.high) / 2:
                continue
            masks = model.masks(image, ends)
            masks["both"] = project(image.shape[:2], ends, radius)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            result["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {k: [int((m & truth).sum()), int(m.sum())] for k, m in masks.items()},
            ]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    record = run(Path(sys.argv[2]), seed)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
