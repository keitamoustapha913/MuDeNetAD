"""Refit only the compatibility network while holding the image evidence fixed."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .connection_witness import describe, fit
from .connection_witness_check import geometry
from .data import load_normals, read


def sample(train, val, test):
    strand = geometry(train)

    def row(im):
        data = describe(im, strand.layout, strand.turn, strand.radius)
        return None if data is None else (data[0], data[2])

    training = [z for im in train if (z := row(im)) is not None]
    x, span = map(np.stack, zip(*training, strict=True))
    mean = x.mean(0)
    std = x.std(0).clip(1)

    def valid(im):
        z = row(im)
        if z is None or not span.min() <= z[1] <= span.max():
            return None
        return torch.from_numpy((z[0] - mean) / std)

    calibration = [v for im in val if (v := valid(im)) is not None]
    images = {
        p.parent.name + "/" + p.stem: valid(read(p))
        for p in sorted(test.glob("*/*.png"))
    }
    return torch.from_numpy((x - mean) / std), calibration, images


def run(root):
    x, calibration, images = sample(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        root / "test",
    )
    output = {}
    for seed in [42, 7, 13, 99, *range(20, 40)]:
        net = fit(x, seed)
        with torch.no_grad():
            limit = float(np.quantile([-net(v).item() for v in calibration], 0.9))
            output[str(seed)] = {
                "limit": limit,
                "scores": {
                    k: -net(v).item() for k, v in images.items() if v is not None
                },
            }
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    values = run(Path(sys.argv[1]))
    with lzma.open(sys.argv[2], "wt") as f:
        json.dump(values, f, allow_nan=False)
