"""Refit normal shape and direction models and record excess candidates."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .slot_pair import calibrate, detect, templates
from .slot_surface import SlotSurface


def evaluate(model, root, val):
    bank = templates(model.model.atlas)
    floor = calibrate(model, bank, val)
    data = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        scores, opts = detect(model, bank, im)
        g = p.parent.name
        t = (
            load_mask(root, g, p, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        data[g + "/" + p.stem] = [
            int(t.sum()),
            scores,
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {"floor": floor, "images": data}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = SlotSurface.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing recurring slots")
    data = evaluate(model, root, val)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
