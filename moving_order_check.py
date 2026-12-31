"""Test sensitivity of patch discovery to training image order."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from moving_patches import Discovery, bands
from normal_parts.data import load_normals
from set_dependence import assess, fit


def compare(train, valid, order):
    model = Discovery.fit(
        train[np.random.default_rng(order).permutation(len(train))[:33]]
    )
    if model is None:
        return None
    r = round((len(model.patch) // 2) * max(train.shape[1:3]) / 192)

    def data(images):
        return np.stack([bands(im, model.locate(im)[0], r) for im in images])

    x, v = data(train), data(valid)
    out = {"count": model.count, "radius": r, "quality": model.score}
    for seed in (42, 7):
        enc = fit(x, seed)
        out[seed] = [assess(enc(z))["frequencies"] for z in (x, v)]
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    for order in range(5):
        print(
            json.dumps(
                [root.name, order, compare(train, valid, order)], allow_nan=False
            ),
            flush=True,
        )
