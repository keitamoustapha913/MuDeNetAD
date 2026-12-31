"""Check change region stability, color dependence and spatial equivariance."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .change_regions import estimate, regions, samples
from .data import read


def learned(views, seeds=(42, 7)):
    return regions(np.mean([estimate(views, s) for s in seeds], axis=0))


def overlap(ref, test):
    return [
        max(
            (float((m & other).sum() / (m | other).sum()) for other in test),
            default=0.0,
        )
        for m in ref
    ]


def controls(images):
    primary = learned(images)
    repeat = learned(images, (13, 91))
    raw = regions(cv.blur(samples(images).mean(0), (5, 5)))
    gray = learned(np.repeat(images.mean(-1, keepdims=True).astype("f"), 3, axis=-1))
    mirrored = [m[:, ::-1] for m in learned(images[:, :, ::-1])]
    result = {"primary": [int(m.sum()) for m in primary]}
    for name, test in [
        ("repeat", repeat),
        ("raw", raw),
        ("gray", gray),
        ("mirrored", mirrored),
    ]:
        result[name] = {
            "areas": [int(m.sum()) for m in test],
            "iou": overlap(primary, test),
        }
    return result


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    images = np.stack(
        [
            cv.resize(read(p), None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
            for p in paths[:: max(1, len(paths) // 80)]
        ]
    )
    return controls(images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: collect(r) for r in args.roots}, allow_nan=False))
