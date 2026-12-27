"""Independently refit the surface stage and recount intersections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise import learn


def recount(paths, root, masks):
    rows = {}
    for p, mask in zip(paths, masks, strict=True):
        g = p.parent.name
        truth = load_mask(root, g, p, mask.shape) if g != "good" else mask & False
        rows[g + "/" + p.stem] = [
            int(truth.sum()),
            int((truth & mask).sum()),
            int(mask.sum()),
        ]
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    paths = sorted(root.glob("test/*/*.png"))
    inspect = learn(train, val, seed)
    photos = [read(p) for p in paths]
    for guard in (True, False):
        rows = recount(paths, root, inspect(photos, guard))
        if rows != archive("site_bruise")[root.name][str(seed)][int(guard)]:
            raise ValueError("Surface results differ")
    print(root.name, seed, "verified")
