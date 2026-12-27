"""Relearn repeated objects and evaluate their local completion."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .slot_surface import SlotSurface


def run(root, folder, seed):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = SlotSurface.learn(train, val, seed)
    data = None
    if model is not None:
        a = model.model.atlas
        images = {}
        data = {
            "mass": model.mass,
            "span": [a.start, a.end],
            "limits": [model.model.short, model.model.weak],
            "images": images,
        }
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            opts = model.options(im)
            g = path.parent.name
            t = (
                load_mask(root, g, path, im.shape[:2])
                if g != "good"
                else im[:, :, 0] < 0
            )
            images[g + "/" + path.stem] = [
                int(t.sum()),
                {k: [int((m & t).sum()), int(m.sum())] for k, m in opts.items()},
            ]
    print(root.name, seed, model is not None, flush=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
