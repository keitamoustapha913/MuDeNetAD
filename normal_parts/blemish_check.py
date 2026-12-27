"""Refit the smooth material model before measuring test overlap."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import blemish
from .data import load_normals, read


def evaluate(net, mask, val, root):
    cal = [blemish.peaks(blemish.evaluate(net, mask, im)[1]) for im in val]
    limits = blemish.limits_from(cal)
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        f, layers, sl = blemish.evaluate(net, mask, read(p))
        opts = blemish.options(f, layers, limits)
        group = p.parent.name
        truth = (
            load_mask(root, group, p, mask.shape)
            if group != "good"
            else np.zeros(mask.shape, bool)
        )
        counts = {
            k: [int((v & truth[sl]).sum()), int(v.sum())] for k, v in opts.items()
        }
        images[group + "/" + p.stem] = [int(truth.sum()), blemish.peaks(layers), counts]
    return {"images": images, "cal": cal, "area": int(mask.sum())}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    mask = blemish.region(train)
    if mask is None:
        raise ValueError("Missing material regions")
    net = blemish.learn(train, mask, seed)
    data = evaluate(net, mask, val, root)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
