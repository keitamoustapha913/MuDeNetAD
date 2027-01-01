"""Score the same conditional color check on each product."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_tint import Tint
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, paired=False):
    def healthy(split):
        return (read(p) for p in sorted((root / split / "good").glob("*.png")))

    from context_tint_pair import PairedTint

    model = (PairedTint if paired else Tint).learn(
        healthy("train"), healthy("validation")
    )
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        masks = list(model.options(im))
        if not paired:
            masks.append(masks[0] & masks[1])
        if not any(m.any() for m in masks):
            continue
        key = path.parent.name + "/" + path.stem
        target = (
            np.zeros(masks[0].shape, bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, masks[0].shape)
        )
        rows[key] = [score(mask, target) for mask in masks]
    return [root.name, model.limits, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), paired="--paired" in sys.argv),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
