"""Measure the same regional outline for every proposed moving inventory alarm."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.object_quantity import footprint
from normal_parts.patch_search import PatchSearch
from normal_parts.warning_cache import score


def check(root):
    train = load_normals(root / "train/good")
    search = PatchSearch.learn(train)
    if search is None:
        return [root.name, len(train), None]
    points = np.stack([search.locate(im) for im in train])
    shape = train.shape[1:3]
    radius = round(search.outer * max(shape) / 192)
    area = footprint(points[:, :-1, :2], shape, radius)
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        group = path.parent.name
        im = read(path)
        if im.shape[:2] != shape:
            raise ValueError("Unexpected frame")
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        rows[group + "/" + path.stem] = score(area, truth)[:2]
    return [root.name, len(train), [search.count, search.outer, int(area.sum()), rows]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps(check(root), allow_nan=False), flush=True)
