"""Measure fine detail after independently locating each expected part."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .imprint import Recheck
from .landmark_targets import correspondence


def landmarks(train, seed, options):
    """Reuse the same normal landmarks when comparing alignment methods."""
    if options and not options[0].startswith("--"):
        with np.load(options[0]) as cache:
            return cache["points"], int(cache["side"])
    detector = learn_landmarks(train, seed, refine=True)
    if detector is None:
        raise ValueError("No stable landmarks")
    points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
    return points, 3 * round(detector.radius * max(train.shape[1:3]) / 96)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    points, side = landmarks(train, seed, sys.argv[4:])
    model = Recheck.learn(train, val, points, side, seed, rotate="--rotate" in sys.argv)
    data = {"limits": model.limits, "images": {}}
    print(seed, model.limits, flush=True)
    for group in ("good", "structural_anomalies", "logical_anomalies"):
        for p in sorted((root / "test" / group).glob("*.png")):
            im = read(p)
            ratios, m = model.predict(im)
            truth = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else np.zeros_like(m)
            )
            data["images"][group + "/" + p.stem] = [
                int(truth.sum()),
                ratios,
                int((m & truth).sum()),
                int(m.sum()),
            ]
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "wt") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
