"""Count warnings on normal training photos reserved from surface fitting."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_surface_pit import MODES, Review


def audit(root, seed, review_type=Review, modes=MODES):
    paths = sorted(root.glob("train/good/*.png"))
    images = [read(p) for p in paths[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    review = review_type.learn(images, valid, seed)
    if review is None:
        return f"{root.name} {seed} inactive"
    counts = dict.fromkeys(modes, 0)
    for path in paths[96:]:
        image = read(path)
        fields = review.options(image, np.zeros(image.shape[:2], bool))
        for name, mask in fields.items():
            counts[name] += int(mask.any())
    return f"{root.name} {seed} reserved {len(paths[96:])} " + " ".join(
        f"{k} {v}" for k, v in counts.items()
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for seed in (42, 7):
            print(audit(root, seed), flush=True)
