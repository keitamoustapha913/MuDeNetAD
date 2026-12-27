"""Audit learned extensions without exposing annotations to inference."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .slot_pair import SlotInspector, choose, detect
from .slot_repair import extension_options


def evaluate(model, root):
    data = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        low, _, opts = model.insert.responses(im)
        scores, pairs = detect(model.surface, model.bank, im)
        sizes = {k: int(v.sum()) for k, v in opts.items()}
        candidate = choose(
            scores,
            {k: int(v.sum()) for k, v in pairs.items()},
            model.floor,
            low,
            model.surface.mass,
            sizes,
            model.limits,
            0,
        )
        if candidate == "softdiffwide":
            score, strength, lines = extension_options(
                model.surface, model.bank, im, opts["softdiff"]
            )
            masks = {k: v | opts[candidate] for k, v in lines.items()}
        else:
            score, strength, masks = 0.0, 0.0, {}
        g = p.parent.name
        t = (
            load_mask(root, g, p, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        data[g + "/" + p.stem] = [
            int(t.sum()),
            score,
            strength,
            sizes["softdiffwide"],
            {k: [int((v & t).sum()), int(v.sum())] for k, v in masks.items()},
        ]
    return {"floor": model.floor, "weak": model.surface.model.weak, "images": data}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = SlotInspector.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing recurring slots")
    data = evaluate(model, root)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
