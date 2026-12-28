"""Measure whether a proposed pair veto could suppress real or artificial damage."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import reciprocal
from . import reciprocal_footprint as body
from .data import load_normals, read
from .site_pair_review import PairReview


def challenge(model, image):
    """Use the same whole-body warning before and after each artificial edit."""
    oriented = image.swapaxes(0, 1) if model.axis else image
    grid = reciprocal.downsample([image])
    if model.axis:
        grid = grid.swapaxes(1, 2)
    masks = body.footprints(body.brightness(grid), model.light_cut)[0]
    for j, mask in enumerate(masks):
        if not mask.any():
            continue
        alert = np.zeros(oriented.shape[:2], bool)
        side = alert[:, ::-1] if j else alert
        w = side.shape[1] // 2
        side[:, :w] = cv.resize(
            mask.astype("uint8"), (w, len(side)), interpolation=cv.INTER_NEAREST
        )
        y, x = np.where(alert)
        cy, cx = round(float(y.mean())), round(float(x.mean()))
        for divisor in (0, 4, 8):
            changed = oriented.copy()
            if divisor:
                radius = max(1, round(np.ptp(x) / divisor))
                changed[
                    max(0, cy - radius) : cy + radius, max(0, cx - radius) : cx + radius
                ] = 0
            yield (
                divisor,
                (changed.swapaxes(0, 1), alert.T) if model.axis else (changed, alert),
            )


def evaluate(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = PairReview.learn(train, val, seed)
    if model is None:
        print(root.name, seed, "inactive", flush=True)
        return
    results = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        group = path.parent.name
        if group == "good":
            cases = challenge(model, image)
        else:
            # The annotation supplies a hypothetical perfect warning only here.
            mask = load_mask(root, group, path, image.shape[:2])
            cases = [(group, (image, mask))]
        for label, (raw, warning) in cases:
            if not warning.any():
                raise ValueError(f"Empty reference on {path}")
            options = model.options(raw, warning)
            results.setdefault(label, []).append([not m.any() for m in options])
    for label, rows in results.items():
        print(
            root.name, seed, label, len(rows), np.sum(rows, axis=0).tolist(), flush=True
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.roots:
        for seed in (42, 7):
            evaluate(path, seed)
