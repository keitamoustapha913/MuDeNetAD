"""Evaluate learned gap outlines on the five collections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_gap_extent import LearnedGaps
from .shared_loose_patch import Inspector


def run(roots, seed, cache=None):
    evaluate(roots, seed, cache, "shared_loose_patch", Inspector, LearnedGaps.learn)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
