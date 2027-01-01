import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_gap import discover
from context_gap_check import stack
from context_gap_vote import VoteReview, expand
from context_trial import select, trial
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root):
    train = stack(root, "train", 6)
    upper = discover(train)
    if upper is None:
        return None
    valid = stack(root, "validation", 1)
    holdout = [read(p) for p in sorted((root / "train/good").glob("*.png"))[1::6]]
    result = {}
    for seed in (42, 7):
        model = VoteReview(train, valid, upper, seed)
        stats = trial(model, holdout)
        choice = select(stats)
        print(
            root.name,
            seed,
            choice,
            stats.get("edge_mean_4"),
            stats.get("interior_mean_4"),
            file=sys.stderr,
            flush=True,
        )
        rows = {}
        if choice:
            _, method, radius = choice
            for p in sorted((root / "test").glob("*/*.png")):
                im = read(p)
                mask = dict(model.options(im)).get(method)
                if mask is None:
                    continue
                group = p.parent.name
                t = (
                    load_mask(root, group, p, im.shape[:2])
                    if group != "good"
                    else np.zeros(im.shape[:2], bool)
                )
                rows[group + "/" + p.stem] = score(expand(mask, radius), t)
        result[seed] = [model.limits, stats, choice, rows]
    return result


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
