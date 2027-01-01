"""Measure excess cells with both component size and learned overlap checks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import discover
from context_cells_check import annotations, measure
from context_pairs import cells, learn, localize, scores
from normal_parts.data import read


def check(root):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    layout = discover(train)
    if layout is None:
        return None
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = photos(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    truth = annotations(root, paths)
    bank, areas, _ = cells(train, layout)
    held, _, _ = cells(valid, layout)
    x, sizes, positions = cells(test, layout)
    typical = float(np.median(areas))

    def evaluate(flags):
        return [
            int(flags.sum()),
            measure(localize(test, layout, positions, flags), truth, keys),
        ]

    methods = {"size": [1.5 * typical, *evaluate(sizes > 1.5 * typical)]}
    for seed in (42, 7):
        model = learn(bank, seed)
        limit = max(0.0, float(scores(model, held).max()))
        methods[str(seed)] = [limit, *evaluate(scores(model, x) > limit)]
    return [
        root.name,
        [a.tolist() for a in layout[0]],
        layout[1],
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        methods,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
