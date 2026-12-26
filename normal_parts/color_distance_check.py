"""Measure color novelty across all products using only normal calibration."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv

from .color_distance import ColorCore, ColorDistance
from .color_mass_gate import ColorMassGate
from .data import load_normals
from .fine_surface_check import evaluate_detector


def run(root, core=False, evidence=False):
    model = (ColorMassGate if evidence else ColorCore if core else ColorDistance).learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good")
    )
    return evaluate_detector(root, model)


if __name__ == "__main__":
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--evidence", action="store_true")
    group.add_argument("--core", action="store_true")
    args = parser.parse_args()
    data = run(args.root, args.core, args.evidence)
    with lzma.open(args.out / f"{args.root.name}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
