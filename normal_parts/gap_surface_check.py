"""Measure compact gap localization on synthetic inserts in held-out normals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .gap_surface import GapSurface
from .landmark_inventory import LandmarkInventory
from .materials import coverage_level
from .nested import NestedInventory
from .variable_regions import regions


def insert(image, distance, rng):
    """Render a shaded four-sided insert in an exposed area of a normal image."""
    candidates = np.argwhere(distance >= 18)
    if not len(candidates):
        return None
    y, x = candidates[rng.integers(len(candidates))]
    corners = cv.boxPoints(((float(x), float(y)), (19.0, 25.0), rng.uniform(0, 360)))
    mask = np.zeros(distance.shape, "f")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    opacity = cv.GaussianBlur(mask, (0, 0), 1.1)
    shadow = cv.GaussianBlur(mask, (0, 0), 3.5)
    change = (opacity - shadow) * rng.uniform(90, 160) + opacity * rng.uniform(-15, 15)
    return np.uint8(np.clip(image + change[..., None], 0, 255)), mask > 0


def audit(model, images):
    rng = np.random.default_rng(2026)
    clean = 0
    scores = []
    for im in images:
        clean += int(model.predict(im) is not None)
        example = insert(im, model.field(im)[3], rng)
        if example is None:
            continue
        changed, target = example
        pred = model.predict(changed)
        neural = model.predict(changed, fallback=False)
        response, visible, _, _ = model.field(changed)
        control = None
        if response.max() > 1.1 * model.limit:
            probs = np.zeros((*response.shape, 3), "f")
            probs[:, :, 2] = 1
            control = model.segment(response, visible, probs)
        scores.append(
            [
                0
                if m is None
                else 2 * np.count_nonzero(m[target]) / (m.sum() + target.sum())
                for m in (control, neural, pred)
            ]
        )
    result = {"images": len(images), "clean_alerts": clean, "insertions": len(scores)}
    if scores:
        for name, values in zip(
            ("whole_region", "network", "with_fallback"),
            np.array(scores).T,
            strict=True,
        ):
            result[name] = {
                "overlap": int((values > 0).sum()),
                "mean_dice": float(values.mean()),
            }
    return result


def run(root, seed):
    images = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    calibration = validation[::2]
    inventory = LandmarkInventory.learn(
        learn_landmarks(images, seed, refine=True), calibration
    )
    if inventory is None or not inventory.fixed:
        return []
    parts = regions(images, inventory, seed)
    level, _ = coverage_level(images)
    results = []
    for part in parts or []:
        if NestedInventory.discover(images, part, level, seed) is None:
            continue
        model = GapSurface.learn(images, part, level, seed)
        if model is not None:
            model.calibrate(calibration)
            results.append(audit(model, validation[1::2]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed)))
