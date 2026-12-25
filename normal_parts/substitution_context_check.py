"""Refit the whole detector and verify every image against the archived replay."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .partition_context_check import recount
from .region_substitution import SubstitutionContext


def evaluate(root, seed):
    model = SubstitutionContext.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    return {"active": model.substitution is not None, "images": recount(root, model)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = evaluate(args.root, args.seed)
    if args.verify:
        from .region_substitution_results import verify_live

        verify_live(
            Path(__file__).resolve().parents[1], args.root.name, str(args.seed), result
        )
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
