"""Refit extension checks from normal photos and count proposed corrections."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import collect, discover
from context_cells_check import annotations, measure
from context_completion import support
from context_tail import extension, learn, predict, samples


def evaluate(tiles, held, observed, sites, layout, shape, truth, keys):
    region = extension(tiles, layout[1])
    cutoff = support(tiles, layout[1])[2]
    bank, valid, test = [samples(x, region) for x in (tiles, held, observed)]
    results = {}
    for seed in (42, 7):
        for mode in ("shift", "remove", "shared"):
            model = learn(bank, seed, remove=mode != "shift", shared=mode == "shared")
            limits, masks = predict(model, valid, test, sites, region, shape, cutoff)
            results[f"{seed}_{mode}"] = [limits, measure(masks, truth, keys)]
    return results


def check(root):
    from normal_parts.data import read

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
    (tiles, _), (held, _), (observed, sites) = [
        collect(ims, layout, True, True) for ims in (train, valid, test)
    ]
    return [
        root.name,
        {key: int(m.sum()) for key, m in zip(keys, truth, strict=True)},
        evaluate(tiles, held, observed, sites, layout, test.shape[1:3], truth, keys),
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
