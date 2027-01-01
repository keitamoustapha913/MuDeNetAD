"""Cross the two scoring and calibration paths to isolate a one-pixel difference."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from count_repair import Fields
from count_repair_check import Segment
from masked_excess import grow
from masked_inventory import patches
from normal_parts.data import load_normals, read
from patch_repair import Inspector
from patch_repair_check import Calibrated


def diagnose(root, seed):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = Inspector(train, seed)

    def labels(images):
        return model.labels(torch.stack([patches(im) for im in images]))

    prior = Fields(labels(train), seed)

    def values(images):
        return prior(None, labels(images), inverse=model.inverse)

    old = Segment(values(valid))
    new = Calibrated(model, valid)
    low, high = new.limits["count32"]
    rows = {}
    for path in sorted((root / "test/logical_anomalies").glob("*.png")):
        image = read(path)
        a, b = values([image])[0, 3], model.maps(image)["count32"]
        if not np.array_equal(a, b):
            raise ValueError("Different score fields")
        field = cv.resize(a, image.shape[1::-1])
        sizes = [
            int(grow(field, h, l).sum())
            for h in (old.high[3], high)
            for l in (old.low[3], low)
        ]
        if len(set(sizes)) != 1:
            rows[path.stem] = sizes
    return [root.name, seed, float(old.low[3]), low, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(diagnose(Path(sys.argv[1]), int(sys.argv[2]))))
