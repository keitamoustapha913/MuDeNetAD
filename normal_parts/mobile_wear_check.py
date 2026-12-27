"""Refit the paired length and surface models on normal photographs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_extent import MobileExtent
from .mobile_wear import calibrate, observe, proposals, response, train


def evaluate(model, rows, held, net, fg, root):
    expected = model.length.model.expected
    tolerance = model.length.model.tolerance
    cal = calibrate(
        rows, [(row, response(net, fg, row)) for row in held], fg, expected, tolerance
    )
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        row = observe(model, im)
        field = response(net, fg, row)
        stats, opts = proposals(row, field, fg, expected, tolerance, cal, im.shape[:2])
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {k: [int((v & truth).sum()), int(v.sum())] for k, v in opts.items()}
        images[group + "/" + p.stem] = [int(truth.sum()), stats, counts]
    return {
        "images": images,
        "expected": expected.tolist(),
        "tolerance": int(tolerance),
        "limits": cal[2:],
        "direction": cal[1].tolist(),
    }


def fit(model, images, val, root, seed):
    rows = [observe(model, im) for im in images]
    held = [observe(model, im) for im in val]
    net, fg = train(rows, seed)
    return evaluate(model, rows, held, net, fg, root)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    images, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileExtent.learn(images, val, seed)
    if model is None:
        raise ValueError("Missing paired inventory")
    data = fit(model, images, val, root, seed)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
