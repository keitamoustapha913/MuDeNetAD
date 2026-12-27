"""Refit normal surface models and count predicted and marked pixels separately."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from . import rupture
from .data import load_normals, read

PAIRS = {"42": (42, 7), "7": (13, 31)}


def evaluate(root, model):
    x, y, w, h = cv.boundingRect(model.mask.astype("uint8"))
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        field = rupture.average(model.nets, im, model.mask)
        group = path.parent.name
        t = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else im[:, :, 0] < 0
        )
        images[group + "/" + path.stem] = [
            int(t.sum()),
            [
                [v, int((mask & t[y : y + h, x : x + w]).sum()), int(mask.sum())]
                for v, mask in (
                    rupture.measure(field),
                    rupture.measure(field - model.bias),
                )
            ],
        ]
    return {"cal": model.cal, "images": images}


def save(folder, name, seed, kind, r):
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{name}{seed}_{kind}.xz", "wt") as f:
        json.dump(r, f, allow_nan=False)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder = map(Path, sys.argv[1:3])
    seed, kind = sys.argv[3:]
    if kind not in ("paired", "flat"):
        raise ValueError("Expected paired or flat")
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = rupture.Surface.learn(train, val, PAIRS[seed], paired=kind == "paired")
    if model is not None:
        save(folder, root.name, seed, kind, evaluate(root, model))
