"""Fit the consensus detector from normal images and recount each binary mask."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .axis_consensus import ConsensusContext
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def evaluate(root, seed):
    model = ConsensusContext.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    rows = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = model.predict(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            rows[group + "/" + path.stem] = count(mask, truth)
    return {"active": model.consensus is not None, "images": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            evaluate(args.root, args.seed), allow_nan=False, separators=(",", ":")
        )
    )
