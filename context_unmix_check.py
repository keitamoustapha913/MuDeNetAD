"""Refit normal occupancy and evaluate learned outlines on excess cells."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import discover
from context_cells_check import annotations, measure
from context_pairs import cells, learn, localize, scores
from context_unmix import crops, proposals
from context_unmix import learn as fit
from normal_parts.data import read


def check(root, stretch):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    layout = discover(train)
    bank, _, sites = cells(train, layout)
    tiles = crops(train, sites)
    held = cells(valid, layout)[0]
    paths = sorted((root / "test").glob("*/*.png"))
    images = photos(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    test, _, positions = cells(images, layout)
    runs = {}
    for seed in (42, 7):
        model = learn(bank, seed)
        flags = scores(model, test) > max(0.0, float(scores(model, held).max()))
        selected = [s for s, f in zip(positions, flags, strict=True) if f]
        net = fit(tiles, layout[1] / 255, seed, stretch=stretch)
        masks = proposals(net, images, selected, layout[1])
        runs[str(seed)] = measure(
            [localize(images, layout, positions, flags)[1], *masks],
            annotations(root, paths),
            keys,
        )
    return [root.name, stretch, runs]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(
                Path(sys.argv[1]),
                {"stretch": True, "plain": False, "oval": "oval", "binary": "binary"}[
                    sys.argv[2]
                ],
            ),
            allow_nan=False,
        )
    )
