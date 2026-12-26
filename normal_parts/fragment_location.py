"""Measure whether a proposed missing fragment is near a learned repeated part."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .fragment_search import FragmentSearch
from .patch_balance_results import read as archive
from .patch_search import PatchSearch


def distance(mask, centers):
    if not mask.any() or not len(centers):
        raise ValueError("Missing evidence")
    d = cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 5)
    x, y = np.rint(centers).astype(int).T
    return float(d[y.clip(0, len(d) - 1), x.clip(0, d.shape[1] - 1)].min())


def run(root, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    search = PatchSearch.learn(train)
    model = FragmentSearch.learn(train, val, seed, search=search)
    source = "fragment_search_results" if seed in (42, 7) else "fragment_search_extra"
    ref = archive(Path(f"normal_parts_{source}.json.xz"))[str(seed)]
    if ref["limits"] != model.limits:
        raise ValueError("Different calibration")
    locations = {}
    for key, (_, choices) in ref["images"].items():
        if "train_peak_1" not in choices:
            continue
        image = read(root / "test" / (key + ".png"))
        mask = model.masks(image)["train_peak_1"]
        if mask.sum() != choices["train_peak_1"][1]:
            raise ValueError("Different warning area")
        peaks = search.locate(image)[:-1, :2]
        locations[key] = distance(mask, peaks)
    return {"radius": 10 / model.scale, "locations": locations}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), seed)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
