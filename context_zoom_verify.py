"""Refit the chosen models and verify pixel agreement on the same candidate."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_zoom import proposal
from context_zoom_fit import ScaleReview
from context_zoom_match import match
from localization_metrics import load_mask
from moving_modes_report import load
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def verify(root, seed):
    review = ScaleReview.train(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    history, limit, net = load(f"context_zoom_fit_{seed}.txt")
    cutoff, template = load("context_zoom_match_results.txt")
    if (
        {str(k): v for k, v in review.history.items()} != history
        or limit != review.limit
        or cutoff != review.cutoff
    ):
        raise ValueError("Different fit")
    counts = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        empty = np.zeros(im.shape[:2], bool)
        mask = review.refine(im, empty)
        if mask.any() != (key in net and key in template):
            raise ValueError(key)
        if not mask.any():
            continue
        t = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else empty
        )
        a, m = match(review.bank, im)
        b, _ = proposal(review.model, im)
        if [a, score(m, t)] != template[key] or [b, score(mask, t)] != net[key]:
            raise ValueError(key)
        counts[key] = score(mask, m)
    if counts.keys() != net.keys() & template.keys():
        raise ValueError("Incomplete photos")
    return counts


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(verify(Path(sys.argv[1]), int(sys.argv[2])), separators=(",", ":"))
    )
