"""Compare the depth network, learned reviewer and color validation."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_edge_depth import Check
from .shared_protrusion import Previous
from .shared_protrusion_report import challenge


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = Check.learn(images, valid, seed)
        if check is not None:
            challenge(check, sorted(root.glob("train/good/*.png"))[96:], seed)
        return check

    evaluate(roots, seed, cache, "shared_part_bend", Previous, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
