"""Refit the occupancy classifier and verify each sparse proposal."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_shrink import learn


def evaluate(root):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    results = {}
    for seed in (42, 7):
        predict = learn(train, val, seed)
        if predict is None:
            return None
        records = {k: {} for k in ("area", "quarters", "healthy", "contrast")}
        for path in sorted(root.glob("test/*/*.png")):
            for key, m in predict(read(path)).items():
                records[key].update(recount([path], root, [m]))
        results[str(seed)] = records
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for arg in sys.argv[1:]:
        root = Path(arg)
        result = evaluate(root)
        if result != archive("site_shrink")[root.name]:
            raise ValueError("Different occupancy proposals")
        print(root.name, "verified", result is not None, flush=True)
