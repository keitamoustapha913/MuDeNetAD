"""Refit normal neural texture and synthetic copy models for fragment recovery."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_copy import learn_metric, train_copy
from .mobile_fragment import options, residual
from .mobile_residue import MobileResidue


def evaluate(model, net, train, val, root):
    metric, levels = learn_metric(model, net, train)
    cal = [residual(model, im)[0] for im in val]
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        stats, mask = residual(model, im)
        opts = (
            options(model, net, metric, levels, im, mask)
            if stats[0] >= model.radius**2 / 2
            else {}
        )
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {k: [int((v & truth).sum()), int(v.sum())] for k, v in opts.items()}
        images[group + "/" + p.stem] = [int(truth.sum()), stats, counts]
    return {"cal": cal, "radius": model.radius, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    with torch.random.fork_rng(devices=[]):
        net = train_copy(train, model, seed)
    data = evaluate(model, net, train, val, root)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
