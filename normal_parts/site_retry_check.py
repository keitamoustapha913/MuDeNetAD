"""Refit normal support and path models, including faint span calibration."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_retry import Overlap


def record(root, model):
    if model is None:
        return None
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else im[:, :, 0] < 0
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {
                key: [int((mask & truth).sum()), int(mask.sum())]
                for key, mask in opts.items()
            },
        ]
    return {"report": model.repaired.limit, "images": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = archive("site_retry_extent")
    for root in map(Path, sys.argv[1:]):
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for s, r in data.items():
            observed = record(root, Overlap.learn(train, val, int(s)))
            if observed != r[root.name]:
                raise ValueError("Different path observations")
            print(root.name, s, "verified", flush=True)
