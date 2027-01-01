import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_damage import Review
from moving_inspector import prepare
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def run(root):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    base = prepare(train, valid)
    if base is None:
        return None
    results = {}
    for seed in (42, 7):
        model = Review(base[0], base[1], base[3], seed)
        rows = {}
        for p in sorted((root / "test").glob("*/*.png")):
            image = read(p)
            v, i, field = model.proposal(image)
            group = p.parent.name
            truth = (
                load_mask(root, group, p, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            rows[group + "/" + p.stem] = [
                round(v, 5),
                i,
                *[score(field > t, truth) for t in (0.2, 0.5, 0.8)],
            ]
        results[seed] = [model.limit, rows]
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in map(Path, sys.argv[1:]):
        print(json.dumps([p.name, run(p)], separators=(",", ":")), flush=True)
