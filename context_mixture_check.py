import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_mixture import Mixture, centered, describe, encode, readings
from normal_parts.data import load_normals, read


def check(root):
    model = Mixture.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        (0, 2, 4, 6),
    )
    if model is None:
        return None
    paths = sorted((root / "test").glob("*/*.png"))
    keys = [p.parent.name + "/" + p.stem for p in paths]
    tiles = encode((read(p) for p in paths), model.search)
    results = {}
    for (margin, seed), (net, info) in model.members.items():
        rows = readings(net, describe(centered(tiles, margin)))
        alerts = {k: v for k, v in zip(keys, rows, strict=True) if v[0] > info[3]}
        results[f"{margin}_{seed}"] = [info, alerts]
    return len(keys), results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))
