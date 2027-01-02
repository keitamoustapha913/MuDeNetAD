"""Evaluate simulated narrow cuts on recurring items."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_fissure import Fissure
from .shared_landmark_filter import Inspector


def run(roots, seed, cache=None, *, audit=None):
    evaluate(
        roots,
        seed,
        cache,
        "shared_landmark_filter",
        Inspector,
        Fissure.learn,
        audit=audit,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
