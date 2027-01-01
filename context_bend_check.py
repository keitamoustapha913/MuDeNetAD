"""Refit partial rotation checks from normal photos and count proposed corrections."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_bend import BendReview, learn, patches, predict, ridge
from context_cells import collect, discover
from context_cells_check import annotations, measure
from context_completion import support
from context_tail import extension


def evaluate(tiles, held, observed, sites, layout, shape, truth, keys, highpass):
    region = extension(tiles, layout[1])
    (bank, rows), (valid, _), (test, _) = [
        patches(x, region) for x in (tiles, held, observed)
    ]
    if highpass == "ridge":
        bank, valid, test = map(ridge, (bank, valid, test))
        cutoff = 40
    else:
        cutoff = support(tiles, layout[1])[2]
    results = {}
    for seed in (42, 7):
        if highpass == "joint":
            model = BendReview(bank, valid, region, rows, shape, cutoff, seed)
            results[str(seed)] = [
                model.limits,
                measure([model.predict(test, sites)], truth, keys),
            ]
            continue
        model = learn(bank, seed)
        limit, masks = predict(model, valid, test, sites, region, rows, shape, cutoff)
        results[str(seed)] = [limit, measure(masks, truth, keys)]
    return results


def check(root, highpass=False):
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
        evaluate(
            tiles, held, observed, sites, layout, test.shape[1:3], truth, keys, highpass
        ),
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "raw"),
            allow_nan=False,
        )
    )
