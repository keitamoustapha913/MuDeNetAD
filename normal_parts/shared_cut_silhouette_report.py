"""Evaluate neural shape recognition on real boxes and two synthetic tasks."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_cut_silhouette import Check, pit
from .shared_cut_texture import Check as RatioCheck
from .shared_cut_texture_report import challenge
from .shared_landmark_filter import Inspector


def run(roots, seed, cache=None, *, audit=None, reference=False):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        model = RatioCheck if reference else Check
        check = model.learn(images, valid, seed)
        if check is not None:
            paths = sorted(root.glob("train/good/*.png"))[96:]
            challenge(check, paths, seed)
            challenge(check, paths, seed, edit=pit, label="dents", trial_seed=816)
        return check

    evaluate(roots, seed, cache, "shared_landmark_filter", Inspector, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Run the earlier axis-ratio check on the same simulated cuts and dents.",
    )
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    args = parser.parse_args()
    run(args.roots, args.seed, reference=args.reference)
