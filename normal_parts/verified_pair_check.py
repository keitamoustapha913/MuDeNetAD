"""Audit fresh pair verification against the previous detector per image."""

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
from .spare_context_check import expected
from .verified_pair import VerifiedPair


def evaluate(root, seed):
    model = VerifiedPair.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    rows = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            record = {}
            mask = model.predict(image, record=record)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            if record:
                record["candidate"] = count(record["candidate"], truth)
            record["result"] = count(mask, truth)
            rows[group + "/" + path.stem] = record
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    rows = evaluate(args.root, args.seed)
    reference = expected(Path("."))[args.root.name][str(args.seed)]
    if rows.keys() != reference.keys():
        raise ValueError("Different image set")
    print(json.dumps(rows, allow_nan=False, separators=(",", ":")))
