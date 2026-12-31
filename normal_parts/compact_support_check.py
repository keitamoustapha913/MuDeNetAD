"""Measure strong neural surplus proposals before radial review."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .compact_support import Support
from .data import load_normals, read
from .live_inventory import fit_mobile
from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray_image


def measure(root, seed):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    inventory = fit_mobile(train, valid, seed)
    if inventory is None:
        return None
    spec = discover(np.stack([gray_image(im) for im in train[:64]]))
    model = Support.fit(train, inventory, spec[4])
    if model is None:
        return None
    result = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            mask = model.propose(read(path))
            if mask is None:
                continue
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            result[group + "/" + path.stem] = count(mask, truth)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, args.seed) for r in args.roots}, separators=(",", ":")
        )
    )
