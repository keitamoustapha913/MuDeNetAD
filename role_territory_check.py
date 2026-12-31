"""Inspect repeated inventory warnings and reproduce their original count triples."""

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
from role_territory import Territory


def check(root):
    def load(split):
        return np.stack(
            [thumbnail(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    train = load("train")
    valid = load("validation")
    result = {}
    for seed in [42, 7]:
        model = Territory.fit(train, valid, seed)
        if model is None:
            result[seed] = None
            continue
        candidates = {}
        for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
            p, key, n, _, _, h, a = line.split()
            if p != root.name or int(a) == 0:
                continue
            path = root / "test" / (key + ".png")
            im = read(path)
            choices = model.candidates(im)
            if not choices or choices["original"].sum() != int(a):
                continue
            truth = (
                load_mask(root, path.parent.name, path, im.shape[:2])
                if path.parent.name != "good"
                else np.zeros(im.shape[:2], bool)
            )
            counts = {k: count(m, truth) for k, m in choices.items()}
            if list(counts["original"]) != list(map(int, (n, h, a))):
                raise ValueError(key)
            candidates[key] = counts
        result[seed] = [model.count, model.radius, model.centers.tolist(), candidates]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
