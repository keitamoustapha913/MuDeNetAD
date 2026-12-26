"""Refit normal context links and measure independent local appearance errors."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from .aligned_novelty import AlignedNovelty
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .landmark_denoise import LandmarkDenoise
from .novelty_support import SupportedNovelty
from .paired_novelty import PairedNovelty
from .shared_composition import SharedComposition

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    flags = parser.add_mutually_exclusive_group()
    for flag, kind in [
        ("--align", AlignedNovelty),
        ("--support", SupportedNovelty),
        ("--denoise", LandmarkDenoise),
    ]:
        flags.add_argument(flag, dest="method", action="store_const", const=kind)
    parser.set_defaults(method=PairedNovelty)
    args = parser.parse_args()
    root, seed = args.root, args.seed
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = SharedComposition.learn(train, val, seed)
    if model.route != "context":
        raise ValueError(model.route)
    probe = args.method.learn(model, train, val, seed)
    print(root.name, probe.limits, flush=True)
    result = evaluate_detector(root, probe)
    with lzma.open(args.out / f"{root.name}-{seed}.json.xz", "wt") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
