"""Measure the effect of breaking correspondence between healthy ends."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .shared_attachment import PositionNet, discover, offset, scans, supports


def control(train):
    layout = discover(train)
    boxes = np.stack([supports(im, *layout[:2]) for im in train])
    turn = int(np.abs(boxes[:, 1, :2] - boxes[:, 0, :2]).mean(0).argmax())
    images = np.rot90(train, turn, axes=(1, 2))
    boxes = np.stack([supports(im, *layout[:2]) for im in images])
    width = float(np.median(boxes[:, :, 2]))
    profiles = np.stack(
        [scans(im, b, width) for im, b in zip(images, boxes, strict=True)]
    )
    data = offset(profiles, width)
    print("Maximum training differences", abs(data[:, 0] - data[:, 1]).max(0))
    for seed in (42, 7):
        shuffled = data.copy()
        shuffled[:, 1] = np.random.default_rng(seed).permutation(data[:, 1])
        for name, points in (("normal", data), ("shuffled", shuffled)):
            net = PositionNet.learn(points, seed)
            print(
                seed,
                name,
                net.index if net.model is not None else "inactive",
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    control(load_normals(Path(sys.argv[1]) / "train/good"))
