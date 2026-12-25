"""Measure sensitivity to periodic structure with identical material and shape."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .mobile_wave import MobileWave


def probe(image, box, radius, rng):
    """Match intensity histograms by shuffling only the interior of a filled ellipse."""
    left, top, w, h = box
    margin = round(2.5 * radius) + 32
    if min(w, h) <= 2 * margin:
        raise ValueError("The learned region is too small for the control")
    x = int(rng.integers(left + margin, left + w - margin))
    y = int(rng.integers(top + margin, top + h - margin))
    theta = rng.uniform(0, np.pi)
    b, a = np.mgrid[-32:32, -32:32]
    u = a * np.cos(theta) + b * np.sin(theta)
    v = b * np.cos(theta) - a * np.sin(theta)
    ellipse = (u / 27) ** 2 + (v / 12) ** 2 <= 1
    intensity = 48 + 16 * np.sin(u * rng.uniform(0.8, 1.4) + rng.uniform(0, 2 * np.pi))
    original = np.uint8(intensity[ellipse])
    truth = np.zeros(image.shape[:2], bool)
    truth[y - 32 : y + 32, x - 32 : x + 32] = ellipse
    regular = image.copy()
    shuffled = image.copy()
    regular[truth] = original[:, None]
    shuffled[truth] = rng.permutation(original)[:, None]
    return regular, shuffled, truth


def check(model, validation, box, radius, seed=128):
    rng = np.random.default_rng(seed)
    scores = []
    for im in validation:
        regular, shuffled, truth = probe(im, box, radius, rng)
        row = []
        for view in (regular, shuffled):
            pred = model.predict(view)
            row.append(
                0
                if pred is None
                else 2 * (pred & truth).sum() / (pred.sum() + truth.sum())
            )
        scores.append(row)
    return {
        name: {
            "overlap": int(np.count_nonzero(values)),
            "mean_dice": float(np.mean(values)),
            "cases": len(values),
        }
        for name, values in zip(
            ("regular", "shuffled"), np.asarray(scores).T, strict=True
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--shuffled-negatives",
        action="store_true",
        help="Treat shuffled insertions as clean during training",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text())
    box = report["regions"][0]
    radius = report["mobile_sector"]["radius"]
    images = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    model = MobileWave.learn(
        images,
        validation,
        box,
        radius,
        report["seed"],
        shuffled_negatives=args.shuffled_negatives,
    )
    print(json.dumps(check(model, validation, box, radius), allow_nan=False))
