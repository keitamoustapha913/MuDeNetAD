"""Refit normal mobile landmarks, pair orientations and inventory verification."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_rank import RankedInventory


def record(root, model):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        opts, confidence = model.inspect(image)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else image[:, :, 0] < 0
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            confidence,
            {
                k: [int((m & truth).sum()), int(m.sum())]
                for k, m in opts.items()
                if m.any()
            },
        ]
    return {"limits": model.surplus.limits, "images": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = RankedInventory.learn(train, val, seed)
    result = record(root, model)
    if result != archive("site_disjoint")[str(seed)][root.name]:
        raise ValueError("Different mobile proposals")
    print(root.name, seed, "verified")
