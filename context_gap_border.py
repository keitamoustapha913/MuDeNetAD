"""Measure border coverage separately from the decision to warn."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_gap_check import discover, load_mask, read, score, stack
from context_gap_report import lines, prior
from context_gap_vote import VoteReview, expand


def check(root, seed):
    train = stack(root, "train", 6)
    valid = stack(root, "validation", 1)
    model = VoteReview(train, valid, discover(train), seed)
    product, (_, records) = lines("context_gap_vote_bags.txt")[0]
    limits, changes = records[str(seed)]
    if product != root.name or model.limits != limits:
        raise ValueError("Different calibration")
    base = prior(seed)
    out = {}
    for k, data in changes.items():
        if "mean" not in data or base[k][2]:
            continue
        path = root / "test" / (k + ".png")
        im = read(path)
        mask = dict(model.options(im))["mean"]
        truth = (
            load_mask(root, path.parent.name, path, mask.shape)
            if path.parent.name != "good"
            else np.zeros_like(mask)
        )
        if score(mask, truth) != data["mean"]:
            raise ValueError(k)
        out[k] = {r: score(expand(mask, r), truth) for r in (2, 4, 8)}
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), int(sys.argv[2])), separators=(",", ":")))
