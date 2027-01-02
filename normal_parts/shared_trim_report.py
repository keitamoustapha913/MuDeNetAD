"""Measure border loss and interior marks on stable bright surfaces."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_repeat_mark import Inspector
from .shared_trim import Trim


def run(roots, seed, cache=None):
    evaluate(roots, seed, cache, "shared_repeat_mark", Inspector, Trim.learn)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
