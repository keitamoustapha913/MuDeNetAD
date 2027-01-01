import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_gap import GapReview, discover, reduce_gray
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def stack(root, group, stride):
    return np.stack(
        [
            reduce_gray(read(p))
            for p in sorted((root / group / "good").glob("*.png"))[::stride]
        ]
    )


def check(root, review=GapReview):
    train = stack(root, "train", 6)
    upper = discover(train)
    if upper is None:
        return None
    valid = stack(root, "validation", 1)
    result = {}
    for seed in (42, 7):
        model = review(train, valid, upper, seed)
        rows = {}
        for p in sorted((root / "test").glob("*/*.png")):
            im = read(p)
            proposals = dict(model.options(im))
            group = p.parent.name
            if proposals:
                t = (
                    load_mask(root, group, p, im.shape[:2])
                    if group != "good"
                    else np.zeros(im.shape[:2], bool)
                )
                rows[group + "/" + p.stem] = {
                    name: score(m, t) for name, m in proposals.items()
                }
        result[seed] = [model.limits, rows]
        print(
            root.name, seed, upper, model.limits, len(rows), file=sys.stderr, flush=True
        )
    return upper, result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    from context_gap_vote import VoteReview

    vote = "--vote" in sys.argv
    for root in map(Path, [a for a in sys.argv[1:] if a != "--vote"]):
        print(
            json.dumps(
                [root.name, check(root, VoteReview if vote else GapReview)],
                separators=(",", ":"),
                allow_nan=False,
            ),
            flush=True,
        )
