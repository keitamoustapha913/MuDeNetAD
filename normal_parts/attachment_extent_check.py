"""Refit normal paired attachment models and record their endpoint decisions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .attachment_extent import AttachmentExtent
from .data import load_normals, read
from .warning_cache import paths, score


def collect(root, seed):
    train, val = [
        load_normals(root / split / "good") for split in ("train", "validation")
    ]
    model = AttachmentExtent.learn(train, val, seed)
    if model is None:
        raise ValueError("No paired model")
    rows = {}
    normal = sum(model.inspect(im) is not None for im in val)
    extent = model.pair.extent
    print(
        seed,
        extent.expected,
        extent.tolerance,
        model.direction.floor,
        normal,
        flush=True,
    )
    total = 0
    for p in paths(root):
        total += 1
        im = read(p)
        result = model.inspect(im)
        if result is None:
            continue
        reverse, old, new, options = result
        t = (
            load_mask(root, p.parent.name, p, im.shape[:2])
            if p.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        k = p.parent.name + "/" + p.stem
        rows[k] = [
            reverse,
            old.tolist(),
            new.tolist(),
            {key: score(m, t) for key, m in options.items()},
        ]
        print(k, rows[k], flush=True)
    return {
        "seed": seed,
        "count": total,
        "normal": normal,
        "expected": extent.expected.tolist(),
        "tolerance": int(extent.tolerance),
        "floor": model.direction.floor,
        "images": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    report = collect(Path(sys.argv[1]), int(sys.argv[2]))
    with lzma.open(sys.argv[3], "wt") as f:
        json.dump(report, f, allow_nan=False)
