"""Compare learned and fixed outline selection on prior tile predictions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_contact_path_report import evaluate
from .shared_outline_choice import Check, Choice, Gain, Previous


def challenge(indices, x, y, seed):
    train = indices % 4 != 0
    if not train.any() or train.all():
        return
    model = Gain.fit(x[train], y[train], seed)
    a, b = model.predict(x[~train])
    # The first three measurements use only masks, excluding both color jumps.
    blind = Gain.fit(x[train, :3], y[train], seed)
    _, mask_only = blind.predict(x[~train, :3])
    target = y[~train]
    print(
        seed,
        len(target),
        *[
            f"{100 * np.mean(target * m):.3f}"
            for m in (np.ones_like(target), a > 0, mask_only > 0, b > 0, target > 0)
        ],
        file=sys.stderr,
        flush=True,
    )


def fit(images, valid, seed):
    check = Check.learn(images, valid, seed)
    return Choice.learn(check, valid, seed, audit=challenge) if check else None


def run(roots, seed, cache=None, *, audit=None):
    evaluate(roots, seed, cache, "shared_tile_review", Previous, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
