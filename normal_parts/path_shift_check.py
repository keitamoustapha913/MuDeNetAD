"""Refit the path model and test simulated shifts away from the attachments."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .path_shift import PathShift, prepare, strongest, supported, windows


def controls(model, val):
    counts = {"intact": 0, "step": 0, "temporary": 0, "bend": 0, "total": 0}
    for m in prepare(val, model.layout, model.turn):
        w = windows(m, model.width)
        if w is None:
            continue
        r = round(model.width)
        x = np.arange(len(w))[:, None] + np.arange(-r, r + 1)[None] - len(w) // 2
        changes = {
            "intact": x * 0,
            "step": x >= 0,
            "temporary": (x >= 0) & (x < 2),
            "bend": np.clip(x / (2 * r) + 0.5, 0, 1),
        }
        for delta in (-0.5, 0.5):
            for name, change in changes.items():
                sample = w.clone()
                sample[:, 1] += torch.tensor(change * delta, dtype=sample.dtype)
                mass, region = strongest(model.score(sample)[0])
                if (
                    mass > model.limit
                    and supported(sample, region)
                    and (name != "step" or region.start <= len(w) // 2 < region.stop)
                ):
                    counts[name] += 1
            counts["total"] += 1
    return counts


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [
        load_normals(root / split / "good") for split in ("train", "validation")
    ]
    for seed in map(int, sys.argv[3:]):
        model = PathShift.learn(train, val, seed)
        if model is None:
            print("no path")
            break
        rec = evaluate_detector(root, model)
        rec["controls"] = controls(model, val)
        print(
            seed,
            model.limits,
            rec["controls"],
            len(rec["images"]),
            flush=True,
        )
        with lzma.open(Path(sys.argv[2]) / f"path_{seed}.xz", "wt") as f:
            json.dump(rec, f, allow_nan=False)
