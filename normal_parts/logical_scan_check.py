"""Evaluate the common logical scan and verify binary masks by PNG round trip."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan import LogicalScan
from .role_vacancy_check import GROUPS


def count(mask, truth):
    if mask.dtype != np.bool_ or mask.shape != truth.shape:
        raise ValueError("Expected a binary prediction on the annotation grid")
    ok, encoded = cv.imencode(".png", np.uint8(mask) * 255)
    if not ok:
        raise ValueError("PNG encoding failed")
    decoded = cv.imdecode(encoded, cv.IMREAD_GRAYSCALE)
    prediction = cv.countNonZero(decoded)
    hits = cv.countNonZero(cv.bitwise_and(decoded, np.uint8(truth)))
    if (
        not np.array_equal(decoded > 0, mask)
        or prediction != mask.sum()
        or hits != (mask & truth).sum()
    ):
        raise ValueError("Pixel recount disagrees")
    return [int(truth.sum()), hits, prediction]


def check(root, seed, *, rows=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = LogicalScan.learn(train, val, seed, rows=rows)
    result = {
        "route": model.route,
        "train": len(train),
        "validation": len(val),
        "images": {},
    }
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            image = read(path)
            mask = model.predict(image, row=None if rows is None else rows[group][i])
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            result["images"][group + "/" + path.stem] = count(mask, truth)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
