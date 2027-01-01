"""Refit the narrow review and verify changes for every previously empty mask."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_identity import IdentityReview
from context_light_report import previous, summary
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    images = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    review = IdentityReview.learn(images, valid, (42, 7, 13, 31), 2)
    if review is None:
        return
    nets = review.nets
    for seed, subset in ((42, nets[:2]), (7, nets[2:])):
        review.nets = subset
        rows = previous(seed)
        changes = {}
        for key, (n, h, p) in rows.items():
            if p:
                continue
            path = root / "test" / (key + ".png")
            image = read(path)
            empty = np.zeros(image.shape[:2], bool)
            mask = review.refine(image, empty)
            if not mask.any():
                continue
            t = (
                load_mask(root, path.parent.name, path, empty.shape)
                if path.parent.name != "good"
                else empty
            )
            if n != t.sum():
                raise ValueError(key)
            rows[key] = changes[key] = score(mask, t)
        yield seed, changes, summary(rows)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for result in check(Path(sys.argv[1])):
        print(*result, flush=True)
