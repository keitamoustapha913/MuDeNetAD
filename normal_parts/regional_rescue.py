"""Refit the patch network and check the final fallback against fresh earlier masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .anchor_progress import compare
from .data import load_normals
from .patch_balance import BalancedPatches
from .patch_mass import fill_empty, regional_limit
from .patch_mass_results import read, replay
from .warning_cache import score, verified_masks


def verify(root, dataset, cache, seed):
    baseline = compare(root)[0][seed]
    data = read(root / "normal_parts_patch_mass.json.xz")[seed]
    expected = replay(baseline["images"], data)["mass"]
    val = load_normals(dataset / "validation/good")
    patches = BalancedPatches.learn(
        load_normals(dataset / "train/good"), val, int(seed)
    )
    limit = regional_limit(patches, val)
    if limit != data["limits"]["mass"]:
        raise ValueError("Threshold changed")
    for key, image, prior, truth in verified_masks(dataset, cache, seed, baseline):
        result = fill_empty(prior, patches, limit, image)
        if score(result, truth) != expected[key]:
            raise ValueError(f"Different prediction on {key}")
    return len(expected)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(verify(Path("."), Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
