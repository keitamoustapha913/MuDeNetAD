"""Estimate where occasional changes occur in otherwise quiet neighborhoods."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions as cr
from .data import read


def excursion(views):
    # Estimate the largest persistent deviations from each location's typical color.
    a = views.astype("f")
    residual = np.abs(a - np.median(a, axis=0)).mean(3)
    return np.percentile(residual, 95, axis=0).astype("f")


def predict(train):
    views = cr.views(train)
    field = excursion(views)
    data = cv.normalize(field, None, 0, 255, cv.NORM_MINMAX).astype("uint8")
    _, mask = cv.threshold(data, 0, 1, cv.THRESH_OTSU)
    return cv.resize(mask, train.shape[2:0:-1], interpolation=cv.INTER_NEAREST) > 0


def matched_area(field, shape, area):
    if not 0 <= area <= np.prod(shape):
        raise ValueError("Invalid area")
    scores = cv.resize(field, shape[::-1], interpolation=cv.INTER_LINEAR)
    chosen = np.argsort(-scores.ravel(), kind="stable")[:area]
    mask = np.zeros(shape, bool)
    mask.flat[chosen] = True
    return mask


def collect(root):
    paths = sorted((root / "train/good").glob("*.png"))
    images = np.stack([read(p) for i, p in enumerate(paths) if i % 5])
    masks = cr.stable(images)
    new = predict(images)
    shape = images.shape[1:3]
    old = np.logical_or.reduce([*masks, np.zeros(shape, bool)])
    matched = matched_area(excursion(cr.views(images)), shape, int(old.sum()))
    del images
    union = old | new
    group = "structural_anomalies"
    counts = {}
    for p in sorted((root / "test" / group).glob("*.png")):
        truth = load_mask(root, group, p, shape)
        counts[p.stem] = [
            int(truth.sum()),
            *[int(np.count_nonzero(m & truth)) for m in (old, matched, new, union)],
        ]
    return {
        "size": int(new.size),
        "areas": [int(a.sum()) for a in [old, matched, new, union]],
        "images": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r) for r in parser.parse_args().roots},
            separators=(",", ":"),
        )
    )
