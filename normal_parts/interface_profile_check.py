"""Test material selection on held-out profiles assembled from two clean views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .interface_profile import InterfaceProfile
from .landmark_inventory import LandmarkInventory
from .materials import Materials
from .variable_regions import regions


def interpolate(row, width):
    """Resample all channels using pixel-center coordinates."""
    pos = (np.arange(width) + 0.5) * len(row) / width - 0.5
    return np.stack([np.interp(pos, np.arange(len(row)), v) for v in row.T], 1)


def paired(first, second, split, fraction, single):
    # The second source has different lighting and texture from the first.
    # A same-type join retains the outer edge response of each view.
    cut = round(len(first) * fraction)
    left = first[:split] if single != 1 else first[split:][::-1]
    right = second[split:] if single != 0 else second[:split][::-1]
    return np.vstack([interpolate(left, cut), interpolate(right, len(first) - cut)])


def controls(group, train, validation, seed):
    model = InterfaceProfile.learn(group, train, validation[::2], seed)
    if model is None:
        return None
    geometry = model.geometry
    split = int((np.unique(geometry.levels) < 0).sum())
    held = validation[1::2]
    profiles = [
        model.profile(row, geometry.support, model.bins).numpy().T for row in held
    ]
    result = {"calibration": model.report(), "cases": {}}

    def check(name, row):
        counts = result["cases"].setdefault(
            name, {"images": 0, "width": 0, "neural": 0}
        )
        counts["images"] += 1
        counts["width"] += int(geometry.predict(row) is not None)
        counts["neural"] += int(model.predict(row) is not None)

    for i, first in enumerate(profiles):
        check("unchanged", held[i])
        second = profiles[(i + 1) % len(profiles)]
        for fraction in (0.05, 0.1, 0.2, 0.3):
            for cut in (fraction, 1 - fraction):
                for single in (None, 0, 1):
                    profile = paired(first, second, split, cut, single)
                    row = np.zeros_like(held[i])
                    row[geometry.support] = profile[model.bins]
                    name = f"shift_{fraction}" if single is None else "single"
                    check(name, row)
    return result


def run(root, seed, *, measure=controls):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation, fixed=True)
    parts = regions(train, inventory, seed)
    if parts is None:
        return []
    model = Materials.learn(train, seed, learn_regions=True, regions=parts)
    fields = [model.classify(im) for im in train[:: max(1, len(train) // 70)]]
    clean = [model.classify(im) for im in validation]
    result = []
    start = 0
    for group in model.groups:
        if len(group) == 2:
            columns = slice(start, start + 2)
            result.append(
                measure(
                    group,
                    [p[:, :, columns] for p in fields],
                    [p[:, :, columns] for p in clean],
                    seed,
                )
            )
        start += len(group)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False))
