"""Measure spatial agreement with direct predictions on every photo."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells_check import annotations
from context_chip_review import ChipInspector
from context_intrusion import Consensus, Intrusion, extend
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, seed, confirmation):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = ChipInspector.fit(train, valid, seed, confirmation)
    one = Intrusion(train, valid, seed)
    pair = Consensus([one, Intrusion(train, valid, confirmation)], valid)
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {}
    for path in paths:
        image = read(path, 320)
        route, original = model.inspect(image, shape)
        masks = [original]
        for net in (one, pair):
            field = net.predict(image, shape) if route == "cells" else None
            masks.append(extend(route, original, field))
        truth = annotations(root, [path])[0]
        counts = [score(m, truth) for m in masks]
        predictions[path.parent.name + "/" + path.stem] = [
            route,
            counts[0],
            {str(i): row for i, row in enumerate(counts) if row != counts[0]},
        ]
    return [root.name, seed, confirmation, predictions]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])),
            allow_nan=False,
        )
    )
