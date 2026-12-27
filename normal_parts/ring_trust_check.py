"""Refit normal-only quality learning and record scores for calibrated proposals."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .ring_trust import Trust


def measure(root, seeds):
    model = Trust(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seeds
    )
    print(root.name, seeds, model.limits, flush=True)
    records = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        group = p.parent.name
        mass, q, mask = model.propose(im)
        truth = load_mask(root, group, p, im.shape[:2]) if group != "good" else None
        values = {}
        if mass > model.limits[0]:
            values["24min"] = [
                int((mask & truth).sum()) if truth is not None else 0,
                int(mask.sum()),
            ]
        records[group + "/" + p.stem] = [
            int(truth.sum()) if truth is not None else 0,
            values,
            mass,
            q,
        ]
    return {"images": records, "limits": model.limits}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seeds = tuple(map(int, sys.argv[3:])) or (42, 7)
    result = measure(root, seeds)
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))
    print(root.name, "finished", flush=True)
