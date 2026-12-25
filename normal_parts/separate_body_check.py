"""Measure independent body evidence on every weak landmark prediction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .orphan_body import project
from .separate_body import SeparateBody


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = np.stack([locate(im) for im in train])
    held = np.stack([locate(im) for im in val])
    minimum = float(held[:, -2, 2].min())
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    model = SeparateBody.learn(train, val, rows, held, radius, seed)
    print(seed, model.low, model.high, file=sys.stderr, flush=True)
    images = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            row = locate(image)
            if row[-2, 2] >= minimum:
                continue
            area, ends = model.inspect(image, row)
            mask = (
                project(image.shape[:2], ends, radius)
                if area
                else np.zeros(image.shape[:2], bool)
            )
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                area,
                int((mask & truth).sum()),
                int(mask.sum()),
                ends.tolist() if area else None,
            ]
    return {"minimum": minimum, "limits": [model.low, model.high], "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
