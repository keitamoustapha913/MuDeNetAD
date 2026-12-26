"""Refit the exercise and measure agreement with integrated incoming masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .displaced_fragment import displaced
from .fragment_search import FragmentSearch
from .substance_results import baseline, read
from .turn_progress import extend
from .warning_cache import score, verified_masks


def run(root, cache, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    model = FragmentSearch.learn(train, val, seed, exercise=displaced)
    print(seed, model.limits, flush=True)
    records = read(Path("normal_parts_turn_support.json.xz"))
    rows = {}
    for s, old in baseline(Path(".")).items():
        prior = extend(old, records[s])
        rows[s] = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": prior}):
            masks = model.masks(im)
            if masks:
                rows[s][k] = {
                    n: [score(p, t), score(p & m, t)] for n, p in masks.items()
                }
    return {"limits": model.limits, "images": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
