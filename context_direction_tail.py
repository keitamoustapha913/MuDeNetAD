"""Check whether corrected body direction helps missing-end estimation."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import collect, discover
from context_cells_check import annotations, measure
from context_completion import support
from context_direction import bodies, fit, orient
from context_tail import extension, learn, predict, samples
from normal_parts.data import read


def coverage(tiles, mask, cutoff):
    bright = tiles[:, mask].mean(-1) > cutoff
    return [len(tiles), int((bright.mean(1) < 0.5).sum()), float(bright.mean())]


def check(root):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = photos(paths)
    layout = discover(train)
    views = [collect(x, layout, True, True) for x in (train, valid, test)]
    keys = [p.parent.name + "/" + p.stem for p in paths]
    region = extension(views[0][0], layout[1])
    cutoff = support(views[0][0], layout[1])[2]
    truth = annotations(root, paths)
    results = {}
    for seed in (42, 7):
        model = fit(bodies(views[0][0], region), seed)
        aligned = [orient(model, *view, region) for view in views]
        bank, held, observed = [samples(x[0], region) for x in aligned]
        limits, masks = predict(
            learn(bank, seed),
            held,
            observed,
            aligned[2][1],
            region,
            test.shape[1:3],
            cutoff,
        )
        results[str(seed)] = [
            coverage(aligned[1][0], region[0], cutoff),
            limits,
            measure(masks, truth, keys),
        ]
    return [root.name, coverage(views[1][0], region[0], cutoff), results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
