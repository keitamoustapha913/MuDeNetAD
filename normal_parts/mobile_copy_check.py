"""Refit normal part models and evaluate synthetic insertion segmentation."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_copy import agreement, candidates, learn_metric, outlines, train_copy
from .mobile_residue import MobileResidue


def evaluate(model, net, train, val, root):
    metric, levels = learn_metric(model, net, train)
    cal = []
    for im in val:
        opts = candidates(model, net, im, metric, levels)
        cal.append([agreement(model, im), {k: v[0] for k, v in opts.items()}])
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        opts = candidates(model, net, im, metric, levels)
        group = p.parent.name
        t = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {}
        for k, (score, v) in opts.items():
            counts[k] = [
                score,
                *[[int((u & t).sum()), int(u.sum())] for u in outlines(v)],
            ]
        images[group + "/" + p.stem] = [int(t.sum()), agreement(model, im), counts]
    return {"cal": cal, "images": images}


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
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
