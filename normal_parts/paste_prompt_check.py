"""Score prompt refinement against verified incoming maps."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .paste_prompt import learn, proposals
from .strip_progress import comparison
from .warning_cache import score, verified_masks


def run(root, cache, seed):
    net = learn(load_normals(root / "train/good"), seed)
    data = {}
    for s, old in comparison(Path("."))[0].items():
        rows = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": old}):
            masks = proposals(net, im, m)
            if masks:
                rows[k] = {n: [score(p, t), score(p & m, t)] for n, p in masks.items()}
        data[s] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
