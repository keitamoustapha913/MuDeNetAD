"""Measure grid recovery under color changes with component centers held fixed."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .layout import Anchors, _ridges, partitions


def recolor(sample):
    """Encode intensity in hue at fixed eight-bit OpenCV luminance."""
    value = np.arange(256)
    green = np.rint((128 - 0.114 * value - 0.299 * (255 - value)) / 0.587)
    palette = np.uint8(np.stack([value, green, 255 - value], axis=1))
    gray = np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in sample])
    return palette[gray]


def check(root, seed):
    normal = load_normals(root / "train/good")
    _, centers = Anchors.learn(normal, seed)
    reference = partitions(normal, centers)
    if reference is None:
        raise ValueError("The original views must have a recoverable grid")

    def recovered(axes):
        return axes is not None and all(
            len(a) == len(b) and max(abs(a - b)) <= 2 for a, b in zip(axes, reference)
        )

    records = {}
    for name, transform in [
        ("original", lambda x: x),
        ("negative", lambda x: 255 - x),
        ("equal_luminance", recolor),
    ]:
        counts = {"bright": 0, "either_sign": 0, "learned": 0}
        for offset in range(5):
            sample = transform(normal[offset::5])
            gray = np.mean(
                [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in sample[::5]], 0
            )
            lines = [gray.mean(i) for i in (0, 1)]
            bright = recovered(_ridges(lines, centers))
            counts["bright"] += int(bright)
            counts["either_sign"] += int(
                bright or recovered(_ridges([-x for x in lines], centers))
            )
            counts["learned"] += int(recovered(partitions(sample, centers)))
        records[name] = counts
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed), indent=2))
