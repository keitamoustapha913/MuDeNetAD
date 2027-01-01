"""Count peak coverage separately from threshold failures on empty masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask
from normal_parts.data import read
from texture_candidates import candidates, fit
from tile_reliability_check import empty


def inspect(root, eligible):
    stats = fit(sorted((root / "train/good").glob("*.png")))
    return evaluate(root, eligible, stats, candidates)


def evaluate(root, eligible, stats, propose):
    limits = {}
    for path in sorted((root / "validation/good").glob("*.png")):
        for method, points in propose(read(path), stats):
            limits[method] = max(limits.get(method, float("-inf")), points[0][2])
    alarms = dict.fromkeys(limits, 0)
    rows = {}
    for product, key in sorted(eligible):
        if product != root.name:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        proposals = dict(propose(image, stats))
        if path.parent.name == "good":
            for name, points in proposals.items():
                alarms[name] += int(points[0][2] > limits[name])
            continue
        truth = load_mask(root, path.parent.name, path, image.shape[:2])
        rows[key] = {}
        for name, points in proposals.items():
            for rank, (y, x, value) in enumerate(points, 1):
                if truth[y, x]:
                    rows[key][name] = [rank, value, value > limits[name]]
                    break
    return [root.name, limits, alarms, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    eligible = empty()
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(inspect(root, eligible), allow_nan=False), flush=True)
