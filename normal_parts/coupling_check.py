"""Refit normal occupancy and evaluate each union of two possible end masks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .coupling import Coupling
from .data import load_normals, read
from .inlay_check import save


def evaluate(root, model):
    if model is None:
        return None
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        g = path.parent.name
        t = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = []
        for bits in range(1, 1 << len(opts)):
            mask = np.zeros_like(t, dtype=bool)
            for j, (_, m) in enumerate(opts):
                if bits & (1 << j):
                    mask |= m
            counts.append([int((mask & t).sum()), int(mask.sum())])
        images[g + "/" + path.stem] = [int(t.sum()), [v for v, _ in opts], counts]
    return {"limits": model.limits, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder = map(Path, sys.argv[1:3])
    seed = sys.argv[3]
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = Coupling.learn(train, val, int(seed))
    if model:
        print(seed, model.limits, model.window.sum(), flush=True)
    save(folder, root, seed, "occupancy", evaluate(root, model))
