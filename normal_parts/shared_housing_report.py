"""Evaluate paired surface damage on the five collections."""

import argparse
from functools import partial
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_gap_extent import Inspector
from .shared_housing import Housing


def run(roots, seed, cache=None, *, refine=True):
    evaluate(
        roots,
        seed,
        cache,
        "shared_gap_extent",
        Inspector,
        partial(Housing.learn, refine=refine),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--coarse",
        action="store_true",
        help="Disable fine registration during training and inspection",
    )
    args = parser.parse_args()
    run(args.roots, args.seed, refine=not args.coarse)
