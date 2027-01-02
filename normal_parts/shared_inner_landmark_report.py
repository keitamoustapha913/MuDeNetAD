"""Evaluate learned landmarks inside recurring items."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_center_heatmap import Inspector
from .shared_contact_path_report import evaluate
from .shared_inner_landmark import Check


def run(roots, seed, cache=None, *, audit=None):
    evaluate(
        roots, seed, cache, "shared_center_heatmap", Inspector, Check.learn, audit=audit
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
