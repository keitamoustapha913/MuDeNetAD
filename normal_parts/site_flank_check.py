"""Refit paired support models and compare all proposed masks to archived counts."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_flank import Flank, sample


def evaluate(root, train, val, seed):
    review = Flank.learn(train, val, seed)
    if review is None:
        return None
    rows = {"neural": {}, "nearest": {}}
    for path in sorted(root.glob("test/*/*.png")):
        for mode, mask in review.options(read(path)).items():
            rows[mode].update(recount([path], root, [mask]))
    scores = {key: [0, 0] for key in rows}
    for im in val:
        item = sample(review.support[0], im)
        if item is None:
            continue
        x, labels, _ = item[0]
        for key, pred in review.predict(x).items():
            scores[key][0] += int((labels == pred).sum())
            scores[key][1] += len(labels)
    return [scores, rows]


def collect(roots):
    result = {"42": {}, "7": {}}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        for s, d in result.items():
            r = evaluate(root, train, val, int(s))
            print(root.name, s, r and r[0], flush=True)
            d[root.name] = r
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_flank"):
        raise ValueError("Different validation results or proposals")
