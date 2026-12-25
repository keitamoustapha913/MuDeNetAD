"""Refit the complete detector and audit precedence between independent masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .attachment_rank import AttachmentContext, accept, proposals
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def compare(before, candidate, obs, row, limit):
    return {
        "overlap": int((before & candidate).sum()),
        "weakest": float(min(row[:2, 2])),
        "separate": bool(accept(before, candidate, obs, row, limit, rule="separate")),
        "supported": bool(accept(before, candidate, obs, row, limit)),
    }


def run(root, seed):
    model = AttachmentContext.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model.rank is None:
        return None
    results = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            before = model.prior.predict(im)
            row = np.column_stack(model.detector.locate(im))
            _, _, _, obs, masks = proposals(model.rank, im, row)
            candidate = masks["contrast"]
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            evidence = (
                compare(before, candidate, obs, row, model.spare_limit)
                if candidate.any()
                else None
            )
            results[group + "/" + path.stem] = [
                count(before, truth),
                count(candidate, truth),
                evidence,
            ]
    return {"limit": model.spare_limit, "images": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), separators=(",", ":"), allow_nan=False))
