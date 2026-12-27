"""Refit all three checks and verify source-pixel intersections."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .extent_mass_results import read
from .fine_surface_check import evaluate_detector
from .patch_balance_results import read as load_record
from .site_fade import PathReview


def evaluate(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    review = PathReview.learn(train, val, seed)
    if review is None:
        return None
    baseline = load_record(Path("normal_parts_strand_results.json.xz"))[str(seed)][
        root.name
    ]
    detached = load_record(Path("normal_parts_loose_strand.json.xz"))
    if evaluate_detector(root, review.original)["images"] != baseline["images"]:
        raise ValueError("Different path baseline")
    if evaluate_detector(root, review.detached)["images"] != detached["images"]:
        raise ValueError("Different detached masks")
    return evaluate_detector(root, review.fade)["images"]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    for arg in sys.argv[2:]:
        root = Path(arg)
        result = evaluate(root, seed)
        if result != read("site_fade")[str(seed)][root.name]:
            raise ValueError("Different fade proposals")
        print(root.name, seed, "verified", result is not None, flush=True)
