"""Measure normal occupancy and record candidate pixel counts."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_agreement import calibrate, measure
from .mobile_residue import MobileResidue


def evaluate(model, root, val):
    limits = calibrate(model, val)
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        ev, opts = measure(model, im)
        group = p.parent.name
        t = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        images[group + "/" + p.stem] = [
            int(t.sum()),
            ev,
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {"limits": limits, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    data = evaluate(model, root, val)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
