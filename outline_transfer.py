"""Hold out each collection in turn when learning outline correspondence."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from outline_correspondence import collect, fit, matches


def evaluate(roots, seed, jitter):
    if len({root.name for root in roots}) != 5 or len(roots) != 5:
        raise ValueError("Five distinct collections required")
    train = {r.name: collect(r / "train/good", seed, jitter=jitter) for r in roots}
    for root in roots:
        held = root.name
        bank = np.concatenate([v for k, v in train.items() if k != held])
        nets = [fit(bank, seed, rich) for rich in (False, True)]
        for shift in (jitter, 2 * jitter):
            valid = collect(root / "validation/good", seed + 1, jitter=shift)
            totals = np.bincount(valid[:, 3], minlength=2)
            if not totals.all():
                raise ValueError("Missing validation class")
            counts = []
            fixed = valid[:, 2] >= 0.75 * np.minimum(valid[:, 0], valid[:, 1])
            for prediction in [matches(net, valid[:, :3]) for net in nets] + [fixed]:
                correct = prediction == valid[:, 3]
                counts.append(np.bincount(valid[correct, 3], minlength=2).tolist())
            yield [seed, shift, held, len(bank), totals.tolist(), counts]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in evaluate(
        list(map(Path, sys.argv[3:])), int(sys.argv[1]), float(sys.argv[2])
    ):
        print(json.dumps(row), flush=True)
