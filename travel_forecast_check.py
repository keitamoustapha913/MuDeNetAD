"""Fit normal-only edge forecasts and evaluate the same incoming warning areas."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from travel_calibration import Calibrated
from travel_forecast import Forecast
from travel_review import TravelReview
from travel_support import discover


def measure(root, seed, rows, calibrated=False):
    model = (Calibrated if calibrated else Forecast).learn(rows, seed)
    review = TravelReview.from_rows(
        rows, seed, model, "adjusted" if calibrated else "reachable"
    )
    out = {}
    for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
        p, key, _, _, _, _, area = line.split()
        if p != root.name or int(area) == 0:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        fields = review.options(im, int(area))
        if not fields:
            continue
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        out[key] = {k: count(m, truth) for k, m in fields.items()}
    return [
        review.largest_fraction,
        [model.observed.tolist(), model.extra.tolist()],
        out,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrated", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        rows = discover(load_normals(root / "train/good"))
        runs = (
            {"42": None}
            if rows is None
            else {s: measure(root, s, rows, args.calibrated) for s in (42, 7)}
        )
        print(json.dumps([root.name, runs], allow_nan=False), flush=True)
