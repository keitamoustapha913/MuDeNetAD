"""Measure whether a count warning survives a change in the observed part radius."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .nested import CountNet
from .patch_origin import appearances


def inspect(net, features):
    if net is None:
        return None
    ids, margin = net.identify(features[None])
    counts = np.bincount(ids[0], minlength=len(net.expected))
    return [bool((counts != net.expected).any()), float(margin[0] / net.limit)]


def run(root, seed):
    train = load_normals(root / "train/good")
    detector = learn_landmarks(train, seed, refine=True)
    radius = detector.radius * max(train.shape[1:3]) / 96

    def views(im):
        row = np.column_stack(detector.locate(im))
        return [appearances(im, row, radius * factor) for factor in (1, 0.5)]

    x = np.stack([views(im) for im in train])
    networks = [CountNet.discover(v, seed) for v in x.transpose(1, 0, 2, 3)]
    result = {}
    for split in (
        "validation/good",
        "test/good",
        "test/logical_anomalies",
        "test/structural_anomalies",
    ):
        for path in sorted((root / split).glob("*.png")):
            result[split + "/" + path.stem] = [
                inspect(net, f)
                for net, f in zip(networks, views(read(path)), strict=True)
            ]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = run(Path(sys.argv[1]), int(sys.argv[2]))
    with lzma.open(sys.argv[3], "wt") as stream:
        json.dump(data, stream, allow_nan=False)
