"""Measure whether synthetic break directions transfer to cut validation components."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .zone_break import ZoneBreak, complete, sign
from .zone_contrast import ZoneContrast
from .zone_fragment import samples, truncate


def check(model, validation, seed=128):
    items = samples(model.contrast, validation)
    if not items:
        raise ValueError("No validation components")
    rng = np.random.default_rng(seed)
    rows = []
    for item in items:
        original, points, _, along, _ = item
        for side in (-1, 1):
            z = truncate(item, rng, side)
            target = original.any(2) & ~z.any(2)
            if side < 0:
                target &= original[:, :, 0] > 0
            c = np.argwhere(z[:, :, 0] > 0)[:, ::-1].mean(0)
            axis = (points - points.mean(0)).T @ (along * side)
            angle = rng.normal(0, 8)
            axis = cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2] @ axis
            preference = sign(model.direction, z, c, axis)
            # Present correct and reversed directions equally often.
            for reverse in (False, True):
                given = -axis if reverse else axis
                confidence = -preference if reverse else preference
                flip = confidence < -np.log(4)
                result = complete(model.net, z, c, -given if flip else given) > 0.3
                hits = (result[32:144, 32:144] & target).sum()
                rows.append(
                    [reverse, flip, 2 * hits / max(1, result.sum() + target.sum())]
                )
    rows = np.asarray(rows)
    return {
        "components": len(items),
        "correct_kept": float(1 - rows[::2, 1].mean()),
        "reversed_corrected": float(rows[1::2, 1].mean()),
        "mean_dice": float(rows[:, 2].mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text())
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    contrast = ZoneContrast.learn(train, report["regions"])
    model = ZoneBreak.learn(contrast, train, report["seed"])
    print(json.dumps(check(model, validation), allow_nan=False))
