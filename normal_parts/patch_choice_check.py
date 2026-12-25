"""Fit the patch boundary policy without opening any test photographs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .patch_choice import ChosenPatches


def run(root, seed):
    model = ChosenPatches.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    return {
        "limits": model.detector.limits,
        "reference": model.detector.reference.tolist(),
        "trials": model.trials,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(Path(sys.argv[2]), int(sys.argv[1])),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
