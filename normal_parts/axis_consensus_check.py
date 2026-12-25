"""Test pose consensus on empty predictions from the archived mobile detector."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .axis_consensus import AxisConsensus
from .data import load_normals, read
from .logical_scan_results import summarize


def run(root, seed, cache=None):
    ref = json.loads(Path("normal_parts_evidence_context_results.json").read_text())[
        root.name
    ][str(seed)]
    base = {k: v["full"] for k, v in ref["images"].items()}
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(image):
            return np.column_stack(detector.locate(image))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = cache
    model = AxisConsensus.learn(train, val, rows, seed)
    if model is None:
        raise ValueError("Missing axis model")
    changes = {
        k: {}
        for k in ("single", "common", "supported", "calibrated", "stable", "short")
    }
    for key, (t, _, p) in base.items():
        if p:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        row = (
            locate(image) if cache is None else cache[path.parent.name][int(path.stem)]
        )
        masks = model.masks(image, row)
        if not any(mask.any() for mask in masks.values()):
            continue
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        if t != truth.sum():
            raise ValueError(key)
        for k, m in masks.items():
            if m.any():
                changes[k][key] = [t, int((truth & m).sum()), int(m.sum())]
    return {
        "floor": model.floor,
        "limit": model.limit,
        "changes": changes,
        "reports": {
            "prior": summarize(base),
            **{k: summarize(base | v) for k, v in changes.items()},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed), separators=(",", ":"), allow_nan=False))
