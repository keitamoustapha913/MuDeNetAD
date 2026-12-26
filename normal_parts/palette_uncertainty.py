"""Audit whether validation differences exceed one standard error across good photos."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .role_palette import candidates


def decide(scores):
    scores = np.asarray(scores)
    if (
        scores.ndim != 2
        or len(scores) != 4
        or scores.shape[1] < 2
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected four sets of finite validation losses")
    means = scores.mean(1)
    best = int(means.argmin())
    se = float(scores[best].std(ddof=1) / np.sqrt(scores.shape[1]))
    delta = float(means[0] - means[best])
    return {
        "best": best,
        "gain": delta,
        "se": se,
        "selected": best if delta > se else 0,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    detector = learn_landmarks(train, seed, refine=True)
    rows, held = (
        np.stack([np.column_stack(detector.locate(im)) for im in images])
        for images in (train, val)
    )
    _, scores = candidates(
        train, val, rows, held, float(getattr(detector, "radius", 3)), seed, hard=True
    )
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(scores.tolist(), stream, allow_nan=False)
