import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score
from spill_object import SpillObject


def check(root, seed, wide=False):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = SpillObject.fit(train, valid, seed, wide=wide)
    if model is None:
        return [root.name, seed, None]
    paths = sorted((root / "test").glob("*/*.png"))
    rows = {}
    for path in paths:
        im = read(path)
        mask = model.propose(im)
        if mask is None:
            continue
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[path.parent.name + "/" + path.stem] = score(mask, truth)
    return [
        root.name,
        seed,
        [len(paths), model.r, model.limit, model.areas.tolist(), rows],
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.seed, args.wide), allow_nan=False))
