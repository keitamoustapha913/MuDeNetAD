"""Compare completion, geometric expansion and unmodified warning outlines."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_cut_texture_report import challenge
from .shared_landmark_filter import Inspector
from .shared_patch_completion import Check, patch
from .shared_relief import pit


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = Check.learn(images, valid, seed)
        if check is not None:
            paths = sorted(root.glob("train/good/*.png"))[96:]
            challenge(check, paths, seed)
            challenge(check, paths, seed, edit=pit, label="dents", trial_seed=816)
            challenge(check, paths, seed, edit=patch, label="patches", trial_seed=817)
        return check

    evaluate(roots, seed, cache, "shared_landmark_filter", Inspector, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
