"""Measure region stability with true and randomly reassigned variation seeds."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .landmark_support import CenterColor
from .variable_regions import occupancy, variation_seeds


def compare(images, inventory, seed):
    stride = max(2, len(images) // 70)
    sample = images[::stride]
    held = images[1::stride]
    shape = images.shape[1:3]
    width = max(3, round(max(shape) / 42) | 1)
    points = variation_seeds(sample, width)
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.prod(shape), len(points), replace=False)
    random = np.column_stack(np.unravel_index(ids, shape))[:, ::-1]
    result = {}
    for name, locations in [("observed", points), ("random", random)]:
        table = CenterColor.learn(sample, [locations] * len(sample), 0, seed).table()
        mask = occupancy(table, sample, width)
        hold = occupancy(table, held, width)
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        x, y = inventory.centers.astype(int).T
        result[name] = [
            {
                "box": row[:4].tolist(),
                "pixels": int(row[-1]),
                "retained": float(hold[labels == j].mean()),
                "landmarks": int((labels[y, x] == j).sum()),
            }
            for j, row in enumerate(stats)
            if j and row[-1] > np.pi * inventory.radius**2
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    images = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    landmarks = learn_landmarks(images, args.seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None or not inventory.fixed:
        parser.error("Expected a stable normal landmark inventory")
    print(json.dumps(compare(images, inventory, args.seed), indent=2))
