"""Measure sensitivity to identical artificial scratches on different normal surfaces."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .conditional_texture import ConditionalTexture
from .data import load_normals
from .range_check import PositionTexture


def scratch(image, rng):
    """Choose a location without access to the detector or any annotations."""
    h, w = image.shape[:2]
    x, y = rng.integers([40, 40], [w - 40, h - 40])
    angle = rng.uniform(0, np.pi)
    dx, dy = np.rint(12 * np.array([np.cos(angle), np.sin(angle)])).astype(int)
    mask = np.zeros((h, w), np.uint8)
    cv.line(mask, (x - dx, y - dy), (x + dx, y + dy), 1, 2)
    alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), 0.8)
    patch = image[y - 15 : y + 16, x - 15 : x + 16]
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    change = -80 if gray.mean() > 127 else 80
    edited = (image + change * alpha[:, :, None]).clip(0, 255).astype("uint8")
    return edited, mask > 0, float(gray.std())


def check(model, validation, test):
    model.calibrate(validation)
    rng = np.random.default_rng(815)
    rows = []
    for image in test:
        edited, mask, spread = scratch(image, rng)
        clean = model.predict(image) > 0
        pred = model.predict(edited) > 0
        hits = (pred & mask).sum()
        rows.append(
            (spread, clean.any(), hits > 0, 2 * hits / (pred.sum() + mask.sum()))
        )
    data = np.array(sorted(rows, key=lambda row: row[0]))
    return {
        label: {
            "images": len(group),
            "clean_alarms": int(group[:, 1].sum()),
            "hits": int(group[:, 2].sum()),
            "mean_dice": float(group[:, 3].mean()),
        }
        for label, group in zip(("smoother", "rougher"), np.array_split(data, 2))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    normal, validation, test = [
        load_normals(args.root / split / "good")
        for split in ("train", "validation", "test")
    ]
    results = {}
    for key in ("position", "42", "7"):
        model = (
            PositionTexture(normal)
            if key == "position"
            else ConditionalTexture.learn(normal, int(key))
        )
        results[key] = check(model, validation, test)
    print(json.dumps(results, indent=2))
