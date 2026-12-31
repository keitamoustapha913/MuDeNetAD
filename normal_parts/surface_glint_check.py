"""Audit exposed-material proposals independently of earlier predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, surface_choice, surface_glint
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def measure(root):
    train = load_normals(root / "train/good")
    regions = change_regions.stable(train)
    i, _, _ = surface_choice.choose(train, regions, 42)
    if i is None:
        return None
    valid = load_normals(root / "validation/good")
    models = {
        key: surface_glint.fit(train, valid, regions[i], guard=guard)
        for key, guard in [("proposals", True), ("unguarded", False)]
    }
    result = {key: {} for key in models}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            for key, model in models.items():
                if model is None:
                    continue
                proposal = model(image, blank)
                if proposal.any():
                    gt = (
                        blank
                        if group == "good"
                        else load_mask(root, group, path, blank.shape)
                    )
                    result[key][group + "/" + path.stem] = count(proposal, gt)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: measure(r) for r in args.roots}, separators=(",", ":")))
