"""Evaluate neural count repair on healthy calibration and real defects."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from count_repair import Fields
from masked_excess import grow
from masked_inventory_check import check
from masked_partition import learned

NAMES = ("local", "local_grown", "global", "global_grown")


class Segment:
    def __init__(self, calibration):
        self.high = calibration.max((0, 2, 3))
        self.low = np.quantile(calibration, 0.95, axis=(0, 2, 3))

    def __call__(self, values, shape):
        result = []
        for name, f, high, low in zip(NAMES, values, self.high, self.low, strict=True):
            grid = cv.resize(f, shape[::-1])
            result.append(
                grow(grid, high, low) if name.endswith("grown") else grid > high
            )
        return result


class CountInspector:
    """Standalone prediction using the learned grouping and whole-product decoder."""

    def __init__(self, train_images, valid_images, seed=42):
        from masked_inventory import patches, vocabulary

        normal = torch.stack([patches(image) for image in train_images])
        self.centers = vocabulary(normal, seed)
        self.order = learned(normal, seed)
        self.fields = Fields(self.labels(normal), seed)
        valid = torch.stack([patches(image) for image in valid_images])
        self.segment = Segment(self.maps(valid))

    def labels(self, bank):
        from masked_inventory import encode

        raw = encode(bank, self.centers)
        return raw.flatten(1)[:, self.order].reshape_as(raw)

    def maps(self, bank):
        return self.fields(None, self.labels(bank), inverse=self.order.argsort())

    def predict(self, image, method="global_grown"):
        from masked_inventory import patches

        scores = self.maps(patches(image)[None])[0]
        return self.segment(scores, image.shape[:2])[NAMES.index(method)]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, root = sys.argv[1:]
    seed = int(seed)
    result = check(
        Path(root),
        seed,
        names=NAMES,
        segment=Segment,
        partition={"learned": learned, "square": None}[mode],
        fit_measure=lambda labels: Fields(labels, seed),
    )
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
