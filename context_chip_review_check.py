"""Compare confidence checks over refitted component models."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import discover
from context_cells_check import annotations, measure
from context_chip_review import ChipReview
from normal_parts.data import read


def check(root, seed):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    model = ChipReview(train, valid, discover(train), seed)
    paths = sorted((root / "test").glob("*/*.png"))
    keys = [p.parent.name + "/" + p.stem for p in paths]
    masks = [{}, {}, {}]
    for i, p in enumerate(paths):
        for rows, part in zip(masks, model.options(read(p, 320)[None]), strict=True):
            if 0 in part:
                rows[i] = part[0]
    return [
        root.name,
        seed,
        [model.limit, model.maximum, model.distance],
        measure(masks, annotations(root, paths), keys),
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
