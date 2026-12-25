"""Intervene on normal component codes without using annotated test images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .atlas import patch
from .data import load_normals, pose, translate
from .detector import Detector


def probe(model, images):
    if model.context is None:
        raise ValueError("No motion regions available for intervention")
    aligned = [translate(im, pose(im, model.template)) for im in images]
    features, positions = zip(*(model.encode(im) for im in aligned))
    codes = np.stack(features)
    groups = codes[:, 0].argmax(1)
    if len(np.unique(groups)) < 2 or np.unique(groups, return_counts=True)[1].min() < 2:
        raise ValueError("Need at least two groups with two validation examples each")
    report = {
        "validation_images": len(images),
        "intact": (model.context.deviations(codes) > 1).sum(0).tolist(),
    }
    for part in range(1, len(model.atlases) + 1):
        for other in (False, True):
            swapped = codes.copy()
            inspect_pixels = bool(model.context.selected[part].any())
            half = model.atlases[part - 1].half
            conflicts = 0
            for i in range(len(images)):
                donor = next(
                    j
                    for j in np.roll(np.arange(len(images)), i)
                    if j != i and (groups[j] != groups[i]) == other
                )
                swapped[i, part] = codes[donor, part]
                if inspect_pixels:
                    sample = aligned[i].copy()
                    destination = patch(sample, positions[i][part - 1], half)
                    destination[:] = patch(
                        aligned[donor], positions[donor][part - 1], half
                    )
                    _, events = model.predict(sample)
                    conflicts += f"conflict_{part}" in events
            key = "different" if other else "same"
            if inspect_pixels:
                report[f"image_swap_{part}_{key}"] = conflicts
            report[f"region_{part}_{key}"] = (
                (model.context.deviations(swapped) > 1).sum(0).tolist()
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    detector = Detector.fit(load_normals(args.root / "train/good"), args.seed)
    validation = load_normals(args.root / "validation/good")
    detector.calibrate(validation)
    print(json.dumps(probe(detector, validation), indent=2))
