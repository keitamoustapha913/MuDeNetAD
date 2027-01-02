"""Evaluate repeating background texture on the five collections."""

import argparse
from functools import partial
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_lattice import Lattice
from .shared_strand import Inspector


def run(roots, seed, cache=None, *, plain=False):
    evaluate(
        roots,
        seed,
        cache,
        "shared_strand",
        Inspector,
        partial(Lattice.learn, plain=plain),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Remove the repeat prediction channels during training and inspection",
    )
    args = parser.parse_args()
    run(args.roots, args.seed, plain=args.plain)
