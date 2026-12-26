"""Check the interior of a proposed blockage against intact openings."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .local_break import reduce
from .opening_scan import OpeningScan, discover


def evidence(gray, mask):
    distance = cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5)
    core = distance >= distance.max() / 2
    values = gray[core].astype("f")
    residual = cv.absdiff(gray, cv.GaussianBlur(gray, (5, 5), 1))
    return np.array([values.mean(), values.std(), residual[core].mean()], dtype=float)


def limits(train):
    images = [reduce(im) for im in train]
    samples = discover(images)
    if not samples:
        return None
    scores = []
    for i, _, _, mask, (x, y) in samples:
        w, h = mask.shape[::-1]
        gray = cv.cvtColor(images[i], cv.COLOR_BGR2GRAY)
        region = np.zeros_like(gray)
        region[y : y + h, x : x + w] = mask
        scores.append(evidence(gray, region))
    return np.quantile(scores, [0.95, 0.99, 1], axis=0)


class Evidence:
    def __init__(self, model, thresholds):
        self.model = model
        self.limits = {
            "thresholds": thresholds.tolist(),
            "count": model.count,
            "calibration": model.limits,
        }

    def masks(self, image):
        proposal = self.model.masks(image).get("val_peak_1")
        if proposal is None:
            return {}
        out = {"raw": proposal}
        gray = cv.cvtColor(reduce(image), cv.COLOR_BGR2GRAY)
        _, labels = cv.connectedComponents(np.uint8(proposal))
        for i in np.unique(labels[proposal]):
            part = labels == i
            mask = cv.resize(
                np.uint8(part), gray.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            if not mask.any():
                continue
            values = evidence(gray, mask)
            for q, row in zip(
                ("95", "99", "max"), self.limits["thresholds"], strict=True
            ):
                flags = values > row
                for name, keep in zip(
                    ("brightness", "spread", "detail", "majority"),
                    [*flags, flags.sum() >= 2],
                    strict=True,
                ):
                    if keep:
                        key = f"{name}_{q}"
                        out[key] = out.get(key, False) | part
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    model = OpeningScan.learn(train, val, seed, mine=True)
    report = evaluate_detector(root, Evidence(model, limits(train)))
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
