"""Refit the whole route and compare all prior and candidate counts per photo."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_pose import PoseReview
from .shared_pose_report import archive, selected
from .warning_cache import score


def verify(root, seed):
    detector = PoseReview.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    base = selected(seed)
    product, expected = archive(seed, True, base)
    if root.name != product:
        raise ValueError("Wrong collection")
    count = len(expected)
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        prior, opts = detector.proposals(im)
        g = p.parent.name
        truth = (
            load_mask(root, g, p, prior.shape)
            if g != "good"
            else np.zeros(prior.shape, bool)
        )
        k = g + "/" + p.stem
        if score(prior, truth) != base[product][k]:
            raise ValueError(f"Different prior on {p}")
        result = {
            key: [delta, *score(mask, truth)[1:]] for key, (delta, mask) in opts.items()
        }
        if expected.pop(k) != [int(truth.sum()), result]:
            raise ValueError(f"Different proposals on {p}")
    if expected:
        raise ValueError("Missing photos")
    print(seed, count)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]), int(sys.argv[2]))
