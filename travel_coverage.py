"""Test cross-fitted adjustments on resampled normal views from a held-out direction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import load_normals
from travel_calibration import estimate, predict
from travel_forecast import clearances, episodes
from travel_support import discover, samples


def coverage(values, seed):
    forecasts = estimate(values, seed)
    results = []
    for i, side in enumerate(values):
        source = np.delete(values, i, axis=0)
        nearest, y = episodes(side[None], np.random.default_rng(2027), 1024)
        raw, constant, adjusted = forecasts[i]
        pred = predict(source, nearest, seed)
        methods = {
            "network": pred,
            "constant": np.full_like(pred, constant),
            "adjusted": np.maximum(0, pred + (adjusted - raw)),
        }
        results.append(
            {
                k: [
                    float((y <= v).mean()),
                    float(np.maximum(0.95 * (y - v), 0.05 * (v - y)).mean()),
                ]
                for k, v in methods.items()
            }
        )
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = discover(load_normals(Path(sys.argv[1]) / "train/good"))
    pos, _ = samples(rows, 42)
    print(
        json.dumps({s: coverage(clearances(pos), s) for s in (42, 7)}, allow_nan=False)
    )
