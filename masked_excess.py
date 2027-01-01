"""Measure overrepresented appearance types and separate alarm and growth thresholds."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from masked_inventory import GRID, SIDE, inventory, logits_for_all, unpack
from masked_inventory_check import check

NAMES = ("context", "grown", "excess", "excess_grown", "region")


def maps(model, labels, *, inverse=None):
    counts = inventory(labels)
    logits = logits_for_all(model, counts)
    surprise = -logits.gather(2, labels)
    # Subtract the surprise of each type under its actual local frequency.
    ratio = counts.clamp_min(1 / SIDE**2).log() - logits
    excess = ratio.gather(2, labels).relu()
    deviance = (counts * ratio).sum(-1, keepdim=True).expand_as(labels)
    values = torch.stack((surprise, excess, deviance), 1)
    if inverse is not None:
        values = values.flatten(2)[:, :, inverse].reshape_as(values)
    grid = unpack(values).reshape(len(labels), 3, GRID * SIDE, GRID * SIDE)
    smooth = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False)
    return smooth[:, [0, 0, 1, 1, 2]].numpy()


def grow(field, high, low):
    strong = field > high
    if not strong.any():
        return strong
    _, labels = cv.connectedComponents((field > low).astype("B"))
    return np.isin(labels, np.unique(labels[strong]))


class Segment:
    def __init__(self, calibration):
        self.high = calibration.max((0, 2, 3))
        self.low = np.quantile(calibration, 0.95, axis=(0, 2, 3))

    def __call__(self, values, shape):
        masks = []
        for name, f, high, low in zip(NAMES, values, self.high, self.low, strict=True):
            field = cv.resize(f, shape[::-1])
            masks.append(
                grow(field, high, low) if name.endswith("grown") else field > high
            )
        return masks


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(
            json.dumps(
                check(
                    root, int(sys.argv[1]), names=NAMES, measure=maps, segment=Segment
                ),
                allow_nan=False,
            ),
            flush=True,
        )
