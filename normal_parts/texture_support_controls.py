"""Measure validation coverage and invariance of support boundaries only."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import texture_supports as supports
from .data import read
from .path_student import crop


def gray(im):
    return cv.cvtColor(cv.cvtColor(im, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR)


def reference(im):
    pair = crop(im)
    if pair is None:
        return None
    start, patch = pair
    return [int(start), int(start + patch.shape[1])]


def collect(root):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    records = {}
    for seed in (42, 7):
        votes, model = supports.train(train, seed)
        turns = int(np.argmax(votes))
        if model is None:
            return None
        rotated, rot_model = supports.train([np.rot90(im) for im in train], seed)
        if rotated[::-1] != votes or rot_model is None:
            raise ValueError("Orientation votes changed")
        rows = []
        for im in valid:
            im = np.rot90(im, turns)
            original = supports.bounds(im, model)
            monochrome = supports.bounds(gray(im), model)
            restored = supports.bounds(np.rot90(im, 2), rot_model)
            if restored is not None:
                restored = [im.shape[1] // 2 - v for v in reversed(restored)]
            rows.append(
                [
                    original,
                    monochrome,
                    restored,
                    reference(im),
                    reference(gray(im)),
                    supports.pair(supports.channels(im)) is not None,
                ]
            )
        records[str(seed)] = {"votes": votes, "rotated": rotated, "validation": rows}
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
