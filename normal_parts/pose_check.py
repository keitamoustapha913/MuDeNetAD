"""Measure sensitivity to proposal perturbations on normal validation images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .composition import fit
from .data import load_normals
from .inventory import gray
from .radial import votes
from .texture import SAMPLES_PER_RADIUS


def check(model, validation, seed, repeats=10):
    extent = getattr(model, "extent", None)
    if extent is None or extent.pose is None:
        raise ValueError("The fitted layout has no oriented extent model")
    rng = np.random.default_rng(seed)
    before = []
    after = []
    count = int(extent.expected.sum())
    for image in validation:
        im = gray(image)
        peaks = votes(im, model.r, model.area)
        lines = np.asarray(
            model.refine(im, peaks[peaks[:, 0] >= model.floor], limit=count)
        )
        if len(lines) != count:
            continue
        aligned = extent.pose.refine(im, lines, model.r)
        axis = lines[:, 4:] - lines[:, 2:4]
        normal = axis[:, ::-1] * [-1, 1]
        for _ in range(repeats):
            # Half an angular search step and up to three pixels in each axis.
            angle = rng.uniform(-np.pi / 60, np.pi / 60, size=(count, 1))
            noisy = lines.copy()
            noisy[:, 2:4] += rng.uniform(-3, 3, size=axis.shape)
            noisy[:, 4:] = noisy[:, 2:4] + axis * np.cos(angle) + normal * np.sin(angle)
            refined = extent.pose.refine(im, noisy, model.r)
            before.extend(np.linalg.norm(lines[:, 4:] - noisy[:, 4:], axis=1))
            after.extend(np.linalg.norm(aligned[:, 4:] - refined[:, 4:], axis=1))
    if not before:
        raise ValueError("No complete validation inventories")
    return {
        "validation_images": len(validation),
        "used_images": len(before) // (count * repeats),
        "perturbations": len(before),
        "mean_before_px": float(np.mean(before)),
        "mean_after_px": float(np.mean(after)),
        "more_stable": int(np.sum(np.array(after) < np.array(before))),
        "half_width_samples": extent.pose.half_width * SAMPLES_PER_RADIUS
        if extent.pose.half_width is not None
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    detector = fit(load_normals(args.root / "train/good"), args.seed)
    print(
        json.dumps(
            check(detector, load_normals(args.root / "validation/good"), args.seed),
            indent=2,
        )
    )
