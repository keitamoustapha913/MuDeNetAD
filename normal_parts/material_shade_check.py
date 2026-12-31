"""Audit regional shade proposals independently of earlier predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import material_chroma, material_shade
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def measure(root, *, chroma=False):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    detector = material_chroma if chroma else material_shade
    model = detector.fit(train, valid, audit=True)
    if model is None:
        return None
    result = (
        {"proposals": {}, "frequent": {}, "dense": {}}
        if chroma
        else {"proposals": {}, "single": {}}
    )
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            for key, proposal in zip(result, model(image, blank), strict=True):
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
    parser.add_argument("--chroma", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, chroma=args.chroma) for r in args.roots},
            separators=(",", ":"),
        )
    )
