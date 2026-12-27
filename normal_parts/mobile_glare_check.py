"""Refit aligned mobile appearance and count test overlap after calibration."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_glare import geometry, limits_from, measure, outline, scores, strips
from .mobile_residue import MobileResidue


def evaluate(model, train, val, root):
    examples = [[a for a, _ in strips(model, im)] for im in train]
    shape = geometry(a for row in examples for a in row)
    cal = [scores(measure(((a, None) for a in row), shape)) for row in examples]
    cal.extend(scores(measure(strips(model, im), shape)) for im in val)
    limits = limits_from(cal)
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        found = measure(strips(model, im), shape)
        stats = scores(found)
        opts = {
            key: [outline(im.shape[:2], v, shape[1], f) for f in (0.2, 0.35, 0.5)]
            for key, v in found.items()
            if stats[key] > limits[key]
        }
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {
            k: [[int((v & truth).sum()), int(v.sum())] for v in masks]
            for k, masks in opts.items()
        }
        images[group + "/" + p.stem] = [int(truth.sum()), stats, counts]
    return {"cal": cal, "shape": shape, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    data = evaluate(model, train, val, root)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
