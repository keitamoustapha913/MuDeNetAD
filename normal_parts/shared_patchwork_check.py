"""Compare simulated insertions and color evidence in discovered materials."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_patchwork import Local, Palette, Patchwork, Shadow
from .warning_cache import score


def measure(root, seed, detector):
    model = detector.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
    )
    if model is None:
        return root.name, None
    records = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        opts = dict(model.options(im))
        g = p.parent.name
        truth = (
            load_mask(root, g, p, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        records[g + "/" + p.stem] = [
            int(truth.sum()),
            {key: [v, *score(mask, truth)[1:]] for key, (v, mask) in opts.items()},
        ]
    return root.name, seed, records


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    mode = parser.add_mutually_exclusive_group()
    for flag, detector in (
        ("--shadow", Shadow),
        ("--palette", Palette),
        ("--local", Local),
    ):
        mode.add_argument(flag, dest="detector", action="store_const", const=detector)
    parser.set_defaults(detector=Patchwork)
    args = parser.parse_args()
    print(
        json.dumps(measure(args.root, args.seed, args.detector), separators=(",", ":"))
    )
