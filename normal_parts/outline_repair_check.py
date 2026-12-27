"""Refit normal contour prediction and audit candidates before fusion."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .outline_repair import fit, measure, segments
from .stable_outline import StableOutline


def evaluate(model, train, seed, root):
    prior = cv.resize(model.outline.prior, train.shape[2:0:-1]) > 0.5
    weights = fit(train, prior, model.outline.threshold, seed)
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        touched, opts = measure(model, weights, im)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {k: [int((v & truth).sum()), int(v.sum())] for k, v in opts.items()}
        images[group + "/" + path.stem] = [int(truth.sum()), touched, counts]
    return {"weights": {k: v.tolist() for k, v in weights.items()}, "images": images}


def validation(model, val, weights):
    prior = cv.resize(model.outline.prior, val.shape[2:0:-1]) > 0.5
    errors = []
    for name, x, target, line in segments(val, prior, model.outline.threshold, 2026):
        pred = x @ weights[name] if name in weights else line
        errors.append([abs(target - line).mean(), abs(target - pred).mean()])
    if not errors:
        raise ValueError("No validation segments")
    return len(errors), np.mean(errors, 0).tolist()


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = StableOutline.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing stable outline")
    data = evaluate(model, train, seed, root)
    print(seed, validation(model, val, data["weights"]))
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
