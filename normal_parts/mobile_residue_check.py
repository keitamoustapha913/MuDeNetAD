"""Refit normal mobile segmentation and record independent candidate overlaps."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_residue import MobileResidue


def evaluate(model, root):
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        g = path.parent.name
        t = load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        images[g + "/" + path.stem] = [
            int(t.sum()),
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    return {
        "limits": model.limits,
        "region": cv.boundingRect(model.region.astype("uint8")),
        "images": images,
    }


def run(root, folder, seed):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    data = evaluate(model, root)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
