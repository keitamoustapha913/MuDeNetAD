"""Compare the spot baseline with different ways to locate a second mark."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import companion
from .shared_blends import Blends, select
from .shared_contact_path_report import evaluate
from .shared_portions import Portions
from .shared_relief import Inspector
from .shared_repeat_mark import Repeat, item_bank
from .shared_spot import Spot


def validate(models, bank):
    """Measure how much the second classifier depends on the first mark."""
    data = companion.pairs(bank, 173, 1400)
    x, y, t = data
    if not len(t):
        return {}
    shuffled = (np.random.default_rng(173).permutation(x), y, t)
    results = {
        mode: companion.diagnostic(model, data, mode) for mode, model in models.items()
    }
    results["shuffled"] = companion.diagnostic(models["paired"], shuffled, "paired")
    return results


def fit(images, valid, seed):
    regions = select(images, Blends.learn(images, valid, seed))
    parts = Portions.learn(regions, images, valid, seed)
    spot = Spot.learn(parts, images, valid, seed)
    check = Repeat.learn(spot, images, seed, controls=True)
    if check is not None:
        crops = item_bank(valid, parts)
        if crops:
            for mode, counts in validate(check.models, np.stack(crops)).items():
                print(seed, mode, *counts, file=sys.stderr)
    return check


def run(roots, seed, cache=None):
    evaluate(roots, seed, cache, "shared_spot", Inspector, fit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
