"""Evaluate learned link surface defects on the five collections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_housing import Inspector
from .shared_strand import Strand


def run(roots, seed, cache=None):
    evaluate(roots, seed, cache, "shared_housing", Inspector, Strand.learn)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
