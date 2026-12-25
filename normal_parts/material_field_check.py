"""Compare matched same-region and different-region inserts in held-out normals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .material_field import MaterialField
from .variable_regions import regions


def compare(model, held, target, donor, seed, *, radius=None, square=False):
    radius = model.width * 2 if radius is None else radius

    def distance(m):
        return cv.distanceTransform(np.uint8(m), cv.DIST_L2, 5)

    targets = np.argwhere(distance(target) > radius + 1)
    donors = np.argwhere(distance(donor) > radius + 1)
    if not len(targets) or not len(donors):
        raise ValueError("No interior with sufficient clearance")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    insert = x**2 + y**2 <= radius**2
    if square:
        # Stay inside the same clearance disk as the circular control.
        insert = np.maximum(abs(x), abs(y)) <= radius / np.sqrt(2)
    dy, dx = y[insert], x[insert]
    controls = {"original": [], "same": [], "other": []}
    for i, image in enumerate(held):
        source = held[(i + 1) % len(held)]
        row, col = targets[rng.integers(len(targets))]
        sy, sx = donors[rng.integers(len(donors))]
        for name, pos in (
            ("original", None),
            ("same", (row, col)),
            ("other", (sy, sx)),
        ):
            edited = image.copy()
            if pos is not None:
                edited[row + dy, col + dx] = source[pos[0] + dy, pos[1] + dx]
            mask = model.predict(edited, seed=seed)
            if mask is None:
                controls[name].append((0, 0, 0))
            else:
                hit = int(mask[row + dy, col + dx].sum()) if pos is not None else 0
                controls[name].append((1, hit, int(mask.sum())))
    result = {}
    for name, rows in controls.items():
        alert, hit, size = np.array(rows).T
        result[name] = {
            "images": len(rows),
            "alerts": int(alert.sum()),
            "overlap": int((hit > 0).sum()),
            "mean_dice": float((2 * hit / (size + len(dy))).mean())
            if name != "original"
            else None,
        }
    return result


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    net = learn_landmarks(train, seed, refine=True)
    if net is None:
        raise ValueError("No recurring primary landmarks")
    inventory = LandmarkInventory.learn(net, validation)
    if inventory is None or not inventory.fixed:
        raise ValueError("No stable fixed inventory")
    parts = regions(train, inventory, seed)
    if not parts:
        raise ValueError("No stable material regions")
    x, y = inventory.centers.astype(int).T
    mixed = [part for part in parts if not part[y, x].any()]
    donor = np.logical_or.reduce([part for part in parts if part[y, x].any()])
    model = MaterialField.learn(train, validation, mixed)
    if model is None:
        raise ValueError("No variable material field")
    return compare(
        model,
        load_normals(root / "test/good"),
        np.logical_or.reduce(mixed),
        donor,
        seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed), indent=2))
