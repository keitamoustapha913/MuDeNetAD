"""Compare learned trace masks on repeated items."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_trace import Trace
from .warning_cache import score


def measure(root, seed):
    model = Trace.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        controls=True,
    )
    if model is None:
        return root.name, seed, None
    records = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        opts = dict(model.options(im))
        g = p.parent.name
        truth = (
            load_mask(root, g, p, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        records[g + "/" + p.stem] = [
            int(truth.sum()),
            {key: [v, *score(mask, truth)[1:]] for key, (v, mask) in opts.items()},
        ]
    return root.name, seed, records


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            measure(
                Path(sys.argv[1]),
                int(sys.argv[2]),
            ),
            separators=(",", ":"),
        )
    )
