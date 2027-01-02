"""Evaluate healthy selection of directional context for inventory verification."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_spoke_groups import Review
from .shared_tip_window import Inspector


def run(roots, seed, cache=None, *, audit=None):
    evaluate(
        roots, seed, cache, "shared_tip_window", Inspector, Review.learn, audit=audit
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
