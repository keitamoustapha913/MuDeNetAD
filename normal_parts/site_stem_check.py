"""Refit normal orientations and verify the full mobile test collection."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .mobile_extent import MobileExtent
from .site_stem import Stem


def record(root, model):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        opts = [model.propose(image, x) for x in (False, True)]
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else image[:, :, 0] < 0
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            *[[int((m & truth).sum()), int(m.sum())] for m in opts],
        ]
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = Stem.learn(MobileExtent.learn(train, val, seed), train)
    result = record(root, model)
    if result != archive("site_stem")[str(seed)][root.name]:
        raise ValueError("Different mobile proposals")
    print(root.name, seed, "verified")
