"""Measure landmark agreement with independent normal-image proposal methods."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import load_normals
from .inventory import Inventory, gray
from .landmarks import LandmarkNet
from .layout import Anchors
from .palette import lookup_labels, regions
from .radial import votes


def references(train, validation):
    """These proxy locations never enter the landmark search or network fit."""
    candidate = Anchors.learn(train, 42)
    if candidate is not None:
        anchor, _ = candidate
        return "palette", [
            regions(lookup_labels(image, anchor.membership), anchor.window)[0]
            for image in validation
        ]
    model = Inventory.learn(train, 42, learn_support=True)
    if model is None:
        return None, []
    rows = []
    for image in validation:
        im = gray(image)
        found = votes(im, model.r, model.area)
        lines = model.refine(im, found[found[:, 0] >= model.floor], limit=None)
        rows.append(
            np.asarray([l[2:4] for l in lines[: len(model.templates)]]).reshape(-1, 2)
            + model.r / 10
        )
    return "template starts", rows


def compare(model, validation, targets, gain, linear):
    matched = complete = points = 0
    errors = []
    for image, target in zip(validation, targets, strict=True):
        edited = np.uint8(np.clip(image * gain, 0, 255))
        p, values = model.locate(edited, linear=linear)
        d = cdist(target, p[: model.count])
        i, j = linear_sum_assignment(d)
        distances = d[i, j]
        ok = (distances < 3 * max(image.shape[:2]) / 96) & np.isfinite(values[j])
        matched += int(ok.sum())
        points += len(target)
        complete += int(len(target) == model.count and ok.all())
        errors.extend(distances)
    return {
        "reference_points": points,
        "matched": matched,
        "complete_images": complete,
        "median_pixels": float(np.median(errors)) if errors else None,
    }


def check(root):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    result = {"images": len(validation)}
    targets = None
    for seed in (42, 7):
        model = LandmarkNet.learn(train, seed)
        if model is None:
            result[str(seed)] = None
            continue
        if targets is None:
            result["reference"], targets = references(train, validation)
        record = {"count": model.count}
        if targets:
            for name, linear in (("projection", True), ("network", False)):
                record[name] = {
                    str(gain): compare(model, validation, targets, gain, linear)
                    for gain in (1, 0.8, 1.2)
                }
        result[str(seed)] = record
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            {root.name: check(root) for root in args.roots}, indent=2, allow_nan=False
        )
    )
