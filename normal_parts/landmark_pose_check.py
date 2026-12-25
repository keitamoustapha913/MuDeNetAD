"""Measure correction of synthetic reversals on intact normal assemblies."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .inventory import Inventory, gray
from .landmarks import LandmarkNet
from .radial import votes


def proposals(model, images):
    for image in images:
        im = gray(image)
        found = votes(im, model.r, model.area)
        disks = found[found[:, 0] >= model.floor]
        lines = model.refine(im, disks, limit=len(model.templates))
        yield image, np.asarray(lines).reshape(-1, 6)


def evaluate(model, validation, test, radius, linear):
    starts = ((image, lines[:, 2:4] + radius / 10) for image, lines in validation)
    if not model.bind(starts, radius, linear=linear):
        return None
    trials = restored = disturbed = intact = skipped = 0
    for image, lines in test:
        if len(lines) != model.count:
            skipped += 1
            continue
        intact += int(np.array_equal(model.orient(image, lines, radius), lines))
        for j in range(len(lines)):
            swapped = lines.copy()
            swapped[j, 2:] = lines[j, 2:].reshape(2, 2)[::-1].ravel()
            recovered = model.orient(image, swapped, radius)
            other = np.arange(len(lines)) != j
            disturbed += int(not np.array_equal(recovered[other], lines[other]))
            restored += int(np.array_equal(recovered, lines))
            trials += 1
    return {
        "trials": trials,
        "all_axes_restored": restored,
        "changed_other_axis": disturbed,
        "original_images": len(test),
        "original_preserved": intact,
        "skipped": skipped,
    }


def check(root):
    train = load_normals(root / "train/good")
    assembly = Inventory.learn(train, 42, learn_support=True)
    if assembly is None:
        raise ValueError("This check requires recurring oriented templates")
    validation, test = [
        list(proposals(assembly, load_normals(root / split / "good")))
        for split in ("validation", "test")
    ]
    result = {}
    for seed in (42, 7):
        model = LandmarkNet.learn(train, seed)
        result[str(seed)] = (
            None
            if model is None
            else {
                label: evaluate(model, validation, test, assembly.r, linear)
                for label, linear in (("projection", True), ("network", False))
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(check(args.root), indent=2))
