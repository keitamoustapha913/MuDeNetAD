"""Check whether a strong dim warning contradicts or supports an earlier mask."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .dim_repetition import DimRepetition
from .patch_balance_results import read
from .warning_cache import score, verified_masks


def resolve(prior, candidate):
    if (prior & candidate).any():
        return prior
    return candidate if candidate.any() else prior


def confident(model, image):
    mask = np.zeros(image.shape[:2], bool)
    _, mass, mean = np.maximum(model.limits["train"], model.limits["val"])
    for (window, part), (_, a, b) in model.parts(image):
        if a > mass and b > mean:
            mask[window] |= part
    return mask


def run(root, cache, seed):
    model = DimRepetition.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        int(seed),
    )
    reference = read(Path("normal_parts_dim_repetition.json.xz")).get(seed)
    if reference and json.loads(json.dumps(model.limits)) != reference["limits"]:
        raise ValueError("Changed fitting limits")
    records = read(Path("normal_parts_trim_live.json.xz"))
    proposals = {}
    results = {}
    for s, record in records.items():
        rows = results[s] = {}
        for key, image, prior, truth in verified_masks(root, cache, s, record):
            if key not in proposals:
                proposals[key] = confident(model, image)
            candidate = proposals[key]
            if candidate.any():
                rows[key] = {
                    "candidate": score(candidate, truth),
                    "shared": score(candidate & prior, truth),
                    "resolved": score(resolve(prior, candidate), truth),
                }
    return {"limits": model.limits, "runs": results}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(Path(sys.argv[2]), Path(sys.argv[4]), sys.argv[1])
    with lzma.open(Path(sys.argv[3]) / f"{sys.argv[1]}.json.xz", "xt") as stream:
        json.dump(result, stream, allow_nan=False)
