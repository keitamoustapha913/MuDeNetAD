"""Refit the shared compact population and evaluate enlarged component candidates."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .dual_inventory import supported
from .fine_surface_check import evaluate_detector
from .magnified_parts import MagnifiedParts
from .set_balance import BalancedParts


def run(root, seed, *, paired=False):
    from .magnified_pair import MagnifiedPair

    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    compact = BalancedParts.learn(train, val, seed)
    if not compact or not supported(compact.validation):
        raise ValueError("No consistent mobile population")
    model = (MagnifiedPair if paired else MagnifiedParts).learn(
        compact, train, val, seed
    )
    if not model:
        raise ValueError("No component support")
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    data = run(root, seed, paired="--paired" in sys.argv[4:])
    print(root.name, seed, data["limits"], flush=True)
    with lzma.open(Path(sys.argv[3]) / f"{root.name}-{seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
