"""Audit where missed defects fall relative to stable areas and movable components."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_exposure
from .data import load_normals, read
from .site_chroma_field import ChromaField
from .site_interior import centers
from .site_inventory_audit import load


def coverage(mask, core, points, radius):
    stable = cv.resize(
        core.astype("B"), mask.shape[::-1], interpolation=cv.INTER_NEAREST
    )
    movable = np.zeros_like(stable)
    for x, y in points:
        movable[y - radius : y + radius, x - radius : x + radius] = 1
    return tuple(int(np.count_nonzero(region & mask)) for region in (stable, movable))


def audit(root, counts):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    field = ChromaField.learn(train, validation, 42, learned=False)
    if field is None:
        raise ValueError("No stable color region")
    for seed, rows in load(counts).items():
        modes = site_exposure.fit(site_exposure.downsample(train), seed)
        support = site_exposure.discover(modes, train)
        if support is None:
            raise ValueError("No moving component support")
        for key, (area, hit, predicted) in rows.items():
            if not area or hit:
                continue
            path = root / "test" / (key + ".png")
            image = read(path)
            points = centers(image, support)
            mask = load_mask(root, path.parent.name, path, image.shape[:2])
            if mask.sum() != area:
                raise ValueError(f"Annotation count mismatch for {key}")
            fixed, moving = coverage(mask, field.core, points, support.scale)
            print(seed, key, predicted, area, fixed, moving, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("counts", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    audit(args.root, args.counts)
