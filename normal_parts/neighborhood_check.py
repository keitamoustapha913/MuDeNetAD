"""Fit the two-scale branch and count every proposed mask before fallback."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .embedding_extent import MaterialNeighborhood
from .partition_context_check import recount
from .patch_origin import PatchOrigin


def run(root, seed, pooled=False, merge=False):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    origin = PatchOrigin.learn(train, val, seed)
    if pooled and origin.active:
        # Keep the identical set of eligible patches but erase region identity.
        import numpy as np

        origin.labels = origin.variable[origin.labels].astype(int)
        origin.variable = np.array([False, True])
    model = MaterialNeighborhood.learn(origin, train, val, seed, merge=merge)
    if model is None:
        return None
    return recount(root, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--pooled", action="store_true")
    controls.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.root, args.seed, args.pooled, args.merge),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
