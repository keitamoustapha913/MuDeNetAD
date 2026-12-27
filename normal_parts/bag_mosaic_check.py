"""Rebuild normal reference grids from local neighbors for neural localization."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .bag_decoder import replace
from .bag_flow import Inventory
from .bag_mosaic import reference
from .bag_repair_check import run
from .bag_shift import match


def prepare(train, query):
    controls, targets = train[-160:-96], train[-96:]
    changed, mask = replace(targets, 42)
    inputs = np.concatenate([controls, changed, query])
    refs = train[:-160]
    model = Inventory.fit(refs)
    n, h, w, c = inputs.shape
    x = (inputs.reshape(n, h * w, c) - model.center) @ model.transform
    mean = model.train.mean(0)
    local = np.stack([reference(model.train, a, (h, w)) for a in x])
    raw = torch.from_numpy(
        np.stack([((x - y) ** 2).mean(-1) for y in (mean, local)], axis=1).reshape(
            n, 2, h, w
        )
    )
    z = torch.log1p(raw / raw[:64].mean(0).clamp_min(0.0001))
    energy = match(refs, query, "center")[0]
    return (z[64:160], mask), z[160:], energy


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    results = run(
        [Path(p) for p in sys.argv[1:]],
        prepare,
        {"mean": [0], "local": [1], "both": [0, 1]},
        ("mean", "local"),
    )
    with lzma.open("normal_parts_bag_mosaic.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
