"""Estimate empty compartment shapes from opposing boundaries of adjacent roles."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .neighbor_strip import discover, gray, neighbors, offset


def cells(shape, centers, strips):
    # Reflect an interior boundary when the opposite neighbor is absent.
    y, x = np.indices(shape, dtype="f")
    masks = []
    for i, c in enumerate(centers):
        constraints = []
        for pair, (mid, axis) in zip(neighbors(centers), strips, strict=True):
            if i not in pair:
                continue
            normal = axis / np.linalg.norm(axis)
            if (mid - c) @ normal < 0:
                normal = -normal
            constraints.append((normal, (mid - c) @ normal))
        mask = np.ones(shape, bool)
        for normal, distance in constraints:
            projection = (x - c[0]) * normal[0] + (y - c[1]) * normal[1]
            mask &= projection <= distance
            if not any(n @ normal < -0.7 for n, d in constraints):
                mask &= projection >= -distance
        masks.append(mask)
    return np.stack(masks)


def check(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    val = load_normals(root / "validation/good")
    inv = LandmarkInventory.learn(model, val)
    if inv is None or not inv.fixed:
        return {}
    images = [gray(im) for im in train[:: max(1, len(train) // 100)]]
    del train, val
    template = np.median(images, axis=0).astype("uint8")
    c = inv.centers
    edges = neighbors(c)
    if any(sum(i in pair for pair in edges) < 2 for i in range(len(c))):
        return {}
    bisectors = [((c[i] + c[j]) / 2, c[i] - c[j]) for i, j in edges]
    strips = discover(template, c)
    regions = {
        "midpoint": cells(template.shape, c, bisectors),
        "edge": cells(template.shape, c, strips),
    }
    rows = {}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            missing, extra = inv.violations(*model.locate(im))
            if not missing or extra:
                continue
            ids = [int(np.linalg.norm(c - p, axis=1).argmin()) for p in missing]
            dx, dy = offset(gray(im), template)
            truth = (
                load_mask(root, group, path, template.shape)
                if group != "good"
                else np.zeros(template.shape, bool)
            )
            maps = {}
            for name, masks in regions.items():
                mask = masks[ids].any(0)
                shifted = (
                    cv.warpAffine(
                        np.uint8(mask),
                        np.float32([[1, 0, dx], [0, 1, dy]]),
                        template.shape[::-1],
                    )
                    > 0
                )
                for m, r in [(name, mask), (name + "_registered", shifted)]:
                    maps[m] = [int((truth & r).sum()), int(r.sum())]
            rows[group + "/" + path.stem] = [int(truth.sum()), ids, maps]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
