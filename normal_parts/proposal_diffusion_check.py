"""Refit normal component discovery and measure the resulting mask boundaries."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .magnified_parts import MagnifiedParts
from .proposal_diffusion import ProposalDiffusion
from .set_balance import BalancedParts


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    compact = BalancedParts.learn(train, val, seed)
    model = MagnifiedParts.learn(compact, train, val, seed)
    return evaluate_detector(root, ProposalDiffusion(model))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    with lzma.open(sys.argv[2], "wt") as stream:
        json.dump(
            {str(seed): run(root, seed) for seed in (42, 7)}, stream, allow_nan=False
        )
