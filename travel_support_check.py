"""Compare neural travel support and the fitted rectangular enclosure."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from travel_support import Support, discover
from vacant_area import Vacancy, train


def measure(root):
    rows = discover(load_normals(root / "train/good"))
    if rows is None:
        return None
    reference = dict(
        map(json.loads, Path("vacant_area_results.txt").read_text().splitlines())
    )[root.name]
    result = {}
    for seed in (42, 7):
        model = Support.learn(rows, seed)
        vacancy = Vacancy(np.asarray(reference[1]), train(rows, seed))
        out = {}
        for key in reference[2][str(seed)]:
            path = root / "test" / (key + ".png")
            image = read(path)
            occupied = vacancy.occupied(image)
            fields = model.maps(image)
            masks = {k: m & ~occupied for k, m in fields.items()}
            truth = load_mask(root, path.parent.name, path, occupied.shape)
            out[key] = {k: count(m, truth) for k, m in masks.items()}
        result[seed] = {"levels": model.levels, "rows": out}
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, measure(root)], allow_nan=False), flush=True)
