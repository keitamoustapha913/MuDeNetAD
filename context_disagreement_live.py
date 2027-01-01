"""Refit an independent upstream inspector and review complete disagreements."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_disagreement import alternatives
from normal_parts.data import load_normals
from patch_context import ContextReview
from vacant_area_live import verify


class ConflictReview:
    def __init__(self, root, seed):
        self.model = ContextReview(
            load_normals(root / "train/good"), load_normals(root / "validation/good")
        )

    def predict(self, image, prior):
        return alternatives(prior, self.model.review(image, prior))["disjoint"]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, index, *paths = sys.argv[1:]
    result = verify(
        Path(folder),
        int(seed),
        list(map(Path, paths)),
        int(index),
        review_factory=ConflictReview,
    )
    print(json.dumps(result, allow_nan=False))
