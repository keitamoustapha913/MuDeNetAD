"""Measure standalone warnings before combining with any saved inspection."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells_check import annotations
from context_intrusion import Consensus, Intrusion
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, seed):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = (
        Consensus([Intrusion(train, valid, s) for s in seed], valid)
        if isinstance(seed, list)
        else Intrusion(train, valid, seed)
    )
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {}
    for path in paths:
        field = model.predict(read(path, 320), shape)
        if field is None:
            continue
        truth = annotations(root, [path])[0]
        predictions[path.parent.name + "/" + path.stem] = [
            score(field > level, truth) for level in (0.25, 0.5, 0.75)
        ]
    return [root.name, seed, len(paths), model.limit, predictions]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(
                Path(sys.argv[1]),
                list(map(int, sys.argv[2:])) if len(sys.argv) > 3 else int(sys.argv[2]),
            ),
            allow_nan=False,
        )
    )
