"""Measure spurious responses on reserved intact images before permitting a gap review."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_gap_check import discover, read, stack
from context_gap_vote import VoteReview


def check(root):
    train = stack(root, "train", 6)
    upper = discover(train)
    if upper is None:
        return None
    valid = stack(root, "validation", 1)
    photos = sorted((root / "train/good").glob("*.png"))
    out = {}
    for seed in (42, 7):
        model = VoteReview(train, valid, upper, seed)
        alerts = {name: [] for name in model.limits}
        for path in photos[1::6]:
            for method, _ in model.options(read(path)):
                alerts[method].append(path.stem)
        print(root.name, seed, alerts, file=sys.stderr, flush=True)
        out[seed] = [model.limits, alerts]
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(
            json.dumps(
                [root.name, check(root)], separators=(",", ":"), allow_nan=False
            ),
            flush=True,
        )
