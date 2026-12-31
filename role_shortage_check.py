"""Evaluate all partial inventories, including singleton and multiple omissions."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.area_landmarks import thumbnail
from normal_parts.data import read
from normal_parts.logical_scan_check import count
from role_shortage import Shortage


def check(root):
    def load(split):
        return np.stack(
            [thumbnail(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    train = load("train")
    valid = load("validation")
    result = {}
    for seed in [42, 7]:
        model = Shortage.fit(train, valid, seed)
        if model is None:
            result[seed] = None
            continue
        out = {}
        for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
            p, key, _, _, _, _, area = line.split()
            if p != root.name or int(area) == 0:
                continue
            path = root / "test" / (key + ".png")
            im = read(path)
            choices = model.options(im, int(area))
            if not choices:
                continue
            truth = (
                load_mask(root, path.parent.name, path, im.shape[:2])
                if path.parent.name != "good"
                else np.zeros(im.shape[:2], bool)
            )
            out[key] = {k: count(m, truth) for k, m in choices.items()}
        result[seed] = [model.roles.count, model.roles.threshold, out]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
