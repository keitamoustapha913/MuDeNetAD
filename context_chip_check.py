"""Compare damage training with and without pose estimation."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import collect, discover
from context_cells_check import annotations, measure
from context_chip import bodies, estimates, learn, localize
from normal_parts.data import read


def check(root, seed):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = photos(paths)
    layout = discover(train)

    def parts(images):
        tiles, sites = collect(images, layout, True, True)
        return bodies(tiles, layout[1]), sites

    bank, _ = parts(train)
    held, _ = parts(valid)
    observed, sites = parts(test)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    truth = annotations(root, paths)
    results = {}
    for mode in ("fixed", "recenter"):
        net = learn(bank, seed, recenter=mode == "recenter")
        limit = float(estimates(net, held).sum((1, 2)).max())
        masks = localize(estimates(net, observed), limit, sites, test.shape[1:3])
        results[mode] = [limit, measure(masks, truth, keys)]
    return [root.name, seed, results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), int(sys.argv[2])), allow_nan=False))
