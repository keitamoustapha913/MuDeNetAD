"""Refit normal support models and count mask overlaps after prediction."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from . import inlay
from .data import load_normals, read

PAIRS = {"42": (42, 7), "7": (13, 31)}


def evaluate(root, model):
    if model is None:
        return None
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        g = path.parent.name
        t = load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        counts = {}
        for name, prop in opts.items():
            counts[name] = []
            for pad in (0, 1, 2):
                mask = inlay.project(prop, t.shape, pad)
                counts[name].append([int((mask & t).sum()), int(mask.sum())])
        images[g + "/" + path.stem] = [int(t.sum()), inlay.scores(opts), counts]
    return {"limits": model.limits.tolist(), "images": images}


def save(folder, root, seed, kind, record):
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}_{kind}.xz", "wt") as f:
        json.dump(record, f, allow_nan=False)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder = map(Path, sys.argv[1:3])
    seed, kind = sys.argv[3:]
    if kind not in ("search", "local"):
        raise ValueError("Invalid alignment")
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = inlay.Inlay.learn(train, val, PAIRS[seed], kind == "search")
    save(folder, root, seed, kind, evaluate(root, model))
