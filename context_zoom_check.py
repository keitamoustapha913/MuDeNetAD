import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_zoom import fit, prepare, proposal
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def evaluate(root, valid, predict):
    limit = max(predict(im)[0] for im in valid)
    changes = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        value, mask = predict(image)
        if value <= limit:
            continue
        group = path.parent.name
        t = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        changes[group + "/" + path.stem] = [value, score(mask, t)]
    return limit, changes


def check(root):
    data = prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    out = {}
    valid = load_normals(root / "validation/good")
    for seed in (42, 7):
        for zoom in (True, False):
            model = fit(data, seed, zoom)
            limit, changes = evaluate(
                root, valid, lambda image, model=model: proposal(model, image)
            )
            out[str(seed) + "_" + str(int(zoom))] = [limit, changes]
    return [int(data[2].sum()), out]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1] == "--scan":
        for path in map(Path, sys.argv[2:]):
            data = prepare(load_normals(path / "train/good"))
            print(path.name, None if data is None else int(data[-1].sum()), flush=True)
            del data
    else:
        print(
            json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":"))
        )
