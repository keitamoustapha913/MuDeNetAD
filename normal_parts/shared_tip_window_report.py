"""Measure early endpoint recognition on the five healthy collections and eligible tests."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path_report import evaluate
from .shared_lattice import Inspector
from .shared_occupancy_strip import find_model
from .shared_roaming import Moving
from .shared_tip_window import Tips


def run(roots, seed, cache=None, cached_model=None):
    def fit(base, images, valid, seed):
        model = find_model(base) if base is not None else cached_model
        return Tips.learn(model, images, valid, seed)

    evaluate(
        roots, seed, cache, "shared_lattice", Inspector, Moving.learn, fit_on_base=fit
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
