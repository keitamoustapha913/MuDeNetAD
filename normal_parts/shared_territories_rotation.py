"""Refit the target layout after a quarter turn, keeping the source encoder fixed."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_atlas import train
from .shared_atlas_report import batch
from .shared_territories import Territories


def check(encoder, images, valid, test):
    original = Territories.learn(encoder, images, valid)
    rotated = Territories.learn(
        encoder, np.rot90(images, 1, (1, 2)), np.rot90(valid, 1, (1, 2))
    )
    if not original or not rotated:
        raise ValueError("Both views require accepted territories")
    scores = []
    alarms = [0, 0]
    for path in test:
        image = read(path)
        a = original.predict(image)
        b = np.rot90(rotated.predict(np.rot90(image)), -1)
        alarms[0] += int(a.any())
        alarms[1] += int(b.any())
        if (a | b).any():
            scores.append((a & b).sum() / (a | b).sum())
    if not scores:
        raise ValueError("No predictions to compare")
    return (
        original.count,
        rotated.count,
        *alarms,
        len(scores),
        round(100 * np.mean(scores), 3),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    target, *sources = map(Path, sys.argv[1:])
    if len(sources) != 4 or len({p.resolve() for p in [target, *sources]}) != 5:
        raise ValueError("Provide a target and four distinct sources")
    banks = [
        batch(sorted((root / "train/good").glob("*.png"))[:96]) for root in sources
    ]
    images = np.stack(
        [read(p) for p in sorted((target / "train/good").glob("*.png"))[:96]]
    )
    valid = np.stack(
        [read(p) for p in sorted((target / "validation/good").glob("*.png"))]
    )
    test = sorted((target / "test").glob("*/*.png"))
    for seed in (42, 7):
        print(seed, *check(train(banks, seed), images, valid, test), flush=True)
