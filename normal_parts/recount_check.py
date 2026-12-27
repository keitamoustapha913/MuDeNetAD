"""Fit normal inventory and record test overlap for all count changes."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .recount import Recount


def evaluate(model, root):
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        stats = model.measure(im)
        g = path.parent.name
        opts = {}
        if stats[0]:
            free = model.space.extract(im)[0]
            opts = {"free": free, "area": model.space.area}
        t = load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        images[g + "/" + path.stem] = [
            int(t.sum()),
            stats,
            {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
        ]
    m = model.model
    return {
        "images": images,
        "valid": m.valid,
        "expected": m.types.expected.tolist(),
        "distance": m.distance,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = Recount.learn(train, val, seed)
    if model is None:
        raise ValueError("No stable mobile inventory")
    result = evaluate(model, root)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(result, f, allow_nan=False)
