"""Refit normal fragment retrieval and measure every proposed outline."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import discover
from context_cells_check import annotations, measure
from context_completion import Completion, learn
from normal_parts.data import read


def check(root):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    layout = discover(train)
    if layout is None:
        return None
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    model = Completion(train, valid, layout)
    paths = sorted((root / "test").glob("*/*.png"))
    test = photos(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    truth = annotations(root, paths)
    results = {}
    rows = model.observations(test)
    for seed in (None, 42, 7):
        net = learn(model.bank, seed) if seed is not None else None
        variants = [
            model.infer(test, net, bounded, brightness, rows)
            for bounded, brightness in [(False, False), (True, False), (False, True)]
        ]
        results[str(seed)] = measure(variants, truth, keys)
    return [
        root.name,
        model.minimum,
        len(model.bank),
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        results,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
