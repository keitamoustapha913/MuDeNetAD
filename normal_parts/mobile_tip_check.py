"""Refit normal endpoints and audit missing landmark projections."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_extent import locate
from .mobile_residue import MobileResidue
from .mobile_tip import MobileTip, endpoints


def evaluate(model, rows, seed, root):
    tip = MobileTip.fit(
        [v for k, v in rows.items() if k.startswith("train/")], model.radius, seed
    )

    def points(k):
        return locate(model.detector, read(root / (k + ".png")))

    tip.calibrate(
        (row, points(k)) for k, row in rows.items() if k.startswith("validation/")
    )
    images = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        group = p.parent.name
        key = group + "/" + p.stem
        stats, opts = tip.measure(
            rows["test/" + key], locate(model.detector, im), im.shape[:2]
        )
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        counts = {k: [int((v & truth).sum()), int(v.sum())] for k, v in opts.items()}
        images[key] = [int(truth.sum()), stats, counts]
    return {
        "limit": tip.limit,
        "half_length": tip.half_length,
        "tolerance": tip.tolerance,
        "expected": tip.expected.tolist(),
        "images": images,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    rows = {
        str(p.relative_to(root).with_suffix("")): endpoints(model, read(p))
        for split in ("train", "validation", "test")
        for p in sorted(root.glob(split + "/*/*.png"))
    }
    data = evaluate(model, rows, seed, root)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
