"""Rescale the motion selection exercise after discovering panels at native size."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from . import panel_motion
from .data import load_normals
from .panel_displacement import Layout


def audit(root, factor, seed):
    def resize(im):
        return cv.resize(im, None, fx=factor, fy=factor, interpolation=cv.INTER_LINEAR)

    def measure(train, valid, center, ref, seed):
        errors = panel_motion.explain(
            map(resize, train),
            map(resize, valid),
            (center + 0.5) * factor - 0.5,
            resize(ref),
            seed,
        )
        fixed, aligned, shuffled = errors
        print(
            root.name,
            center,
            factor,
            fixed,
            aligned,
            shuffled,
            panel_motion.predictable(*errors),
            flush=True,
        )
        return errors

    Layout.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        measure,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("factor", type=float, choices=(0.5, 1, 2))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    audit(args.root, args.factor, args.seed)
