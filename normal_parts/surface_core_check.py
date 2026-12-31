"""Measure signed appearance changes with three search regions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .surface_core import fit_images


def measure(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    predict = fit_images(train, valid, audit=True)
    if predict is None:
        return None
    result = {"base": {}, "core": {}, "wide": {}, "extended": {}, "bounded": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            for records, proposal in zip(result.values(), predict(image), strict=True):
                if proposal.any():
                    gt = (
                        blank
                        if group == "good"
                        else load_mask(root, group, path, blank.shape)
                    )
                    records[group + "/" + path.stem] = count(proposal, gt)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: measure(r) for r in args.roots}, separators=(",", ":")))
