"""Evaluate shared normal appearance on all photos before combining warnings."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .material_patch import features
from .shared_local_flow import LocalFlow
from .warning_cache import score


def run(root, seed):
    model = LocalFlow.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        shape = im.shape[:2]
        options = dict(model.options(features(im), shape))
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(v, truth)[1:] for k, v in options.items()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[2:]:
        print(
            json.dumps(run(Path(root), int(sys.argv[1])), separators=(",", ":")),
            flush=True,
        )
