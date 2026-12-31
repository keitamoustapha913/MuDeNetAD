"""Refit the inspector and verify spatial role assignments on the original masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.area_landmarks import thumbnail
from normal_parts.data import read
from role_territory import Territory
from vacant_area_live import verify


def fit_review(root, seed):
    def load(split):
        return np.stack(
            [thumbnail(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    return Territory.fit(load("train"), load("validation"), seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, index, *roots = sys.argv[1:]
    result = verify(
        Path(folder),
        int(seed),
        list(map(Path, roots)),
        int(index),
        review_factory=fit_review,
    )
    reference = dict(
        map(json.loads, Path("role_territory_results.txt").read_text().splitlines())
    )[result[0]]
    expected = {k: v["network"] for k, v in reference[seed][3].items()}
    if expected != result[3]:
        raise ValueError("Live changes differ from replay")
    print(json.dumps(result, allow_nan=False))
