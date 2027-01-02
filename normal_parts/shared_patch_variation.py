"""Measure whether local calibration and spatial averaging improve warning coverage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .data import read
from .shared_dense_transfer import metrics
from .shared_patch_transfer import Reference, describe, maps


def scale(samples):
    high = np.max(samples, axis=0)
    return np.maximum(cv.blur(high, (5, 5)), np.median(high) * 0.25 + 1e-6)


def variants(field, usual):
    local = field / usual
    return {
        "distance": field,
        "relative": local,
        "area": cv.blur(field, (11, 11)),
        "relative_area": cv.blur(local, (11, 11)),
    }


def run(root):
    paths = sorted(root.glob("train/good/*.png"))
    if len(paths) < 192:
        raise ValueError("Need 192 normal examples")
    reference = Reference.learn(np.stack([describe(read(path)) for path in paths[:96]]))

    def score(im):
        return maps(describe(im), reference, {})["distance"]

    usual = scale([score(read(path)) for path in paths[96:192]])
    validation = [
        variants(score(read(p)), usual)
        for p in sorted(root.glob("validation/good/*.png"))
    ]
    truth = []
    labels = []
    values = []
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        values.append(variants(score(im), usual))
        labels.append(p.parent.name)
        truth.append(
            np.zeros(im.shape[:2], bool)
            if labels[-1] == "good"
            else load_mask(root, labels[-1], p, im.shape[:2])
        )
    for key in validation[0]:
        peaks = sorted(float(v[key].max()) for v in validation)
        for method, limit in [("max", peaks[-1]), ("third", peaks[-3])]:
            for group in ("logical", "structural", "combined"):
                ids = [
                    i
                    for i, label in enumerate(labels)
                    if label == "good"
                    or group == "combined"
                    or label == group + "_anomalies"
                ]
                summary = metrics(
                    [values[i][key] - limit / 2 for i in ids],
                    [truth[i] for i in ids],
                    limit / 2,
                )
                yield f"{root.name} {method} {key} {group} {summary}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        for line in run(root):
            print(line, flush=True)
