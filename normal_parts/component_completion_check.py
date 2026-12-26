"""Evaluate missing silhouette learning on repeated parts."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .component_completion import Completion
from .data import load_normals
from .fine_surface_check import evaluate_detector
from .landmark_support import CenterColor
from .landmark_targets import correspondence


def run(root, seed, stage="network"):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    table = CenterColor.learn(train, points, radius, seed).table()
    from .cut_shape import CutShape
    from .extension_fit import ExtensionFit
    from .insert_outline import Outline
    from .paired_ends import PairedEnds
    from .shape_remainder import Remainder
    from .tinted_shape import TintedShape

    if stage == "network":
        model = Completion.learn(train, val, table, seed)
    elif stage == "outline":
        model = Outline.learn(train, val, table, seed)
    elif stage == "extension":
        model = ExtensionFit.learn(train, val, table)
    elif stage == "paired":
        model = PairedEnds.learn(train, val, table, seed)
    else:
        model = {"missing": Remainder, "tint": TintedShape, "cut": CutShape}[
            stage
        ].learn(train, val, table)
    if model is None:
        raise ValueError("No recurring silhouette")
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--stage",
        choices=("network", "missing", "tint", "cut", "paired", "extension", "outline"),
        default="network",
    )
    args = parser.parse_args()
    data = run(args.root, args.seed, args.stage)
    with lzma.open(args.out / f"{args.seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
