"""Reconstruct complete region warnings and verify them against paired counts."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.live_mobile import gray
from normal_parts.logical_scan_check import count
from vacant_area import Vacancy, interior, train


def check(root):
    data = Vacancy.prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    margin, rows = data
    models = {seed: Vacancy(margin, train(rows, seed)) for seed in (42, 7)}
    result = {}
    for seed, model in models.items():
        updates = {}
        for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
            p, key, n, _, _, h, a = line.split()
            if p != root.name or int(a) == 0:
                continue
            path = root / "test" / (key + ".png")
            image = read(path)
            mask = model.region(image)
            if mask is None or mask.sum() != int(a):
                continue
            inside = interior(gray(image))
            occupied = model.occupied(image)
            choices = {
                "region": mask,
                "inside": mask & inside,
                "exclude": mask & ~occupied,
                "both": model.predict(image, mask),
            }
            assert np.array_equal(choices["both"], mask & inside & ~occupied)
            truth = (
                load_mask(root, path.parent.name, path, mask.shape)
                if path.parent.name != "good"
                else np.zeros_like(mask)
            )
            counts = {k: count(m, truth) for k, m in choices.items()}
            if list(counts["region"]) != list(map(int, (n, h, a))):
                raise ValueError(key)
            updates[key] = counts
        result[seed] = updates
    return [len(rows), margin.tolist(), result]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
