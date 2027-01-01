"""Measure material and background alarms independently across collections."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_intrusion import Exposure, Palette
from .warning_cache import score


def run(root):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    palette = Palette(train, valid)
    exposure = {s: Exposure.learn(train, valid, s) for s in (42, 7)}
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        opts = palette.options(im)
        for s, model in exposure.items():
            if model is not None:
                opts.update({key + str(s): v for key, v in model.options(im).items()})
        g = path.parent.name
        truth = (
            load_mask(root, g, path, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[g + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(v, truth)[1:] for k, v in opts.items() if v.any()},
        ]
    return root.name, [s for s, m in exposure.items() if m is not None], rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in map(Path, sys.argv[1:]):
        print(json.dumps(run(p), separators=(",", ":")), flush=True)
