"""Simulate curved splits with independently illuminated lips on healthy patches."""

import cv2 as cv
import numpy as np

from . import blemish
from .data import load_normals, read
from .surface_choice import split


def score(net, mask, image):
    field = blemish.field(net, mask, image)
    return [cv.blur(field, (w, w)) for w in (5, 15, 31)]


def predict(fields, limits):
    peaks = np.asarray(blemish.peaks(fields))
    excess = (peaks - limits) / np.maximum(1, abs(limits))
    best = excess.argmax()
    if excess[best] <= 0:
        return np.zeros_like(fields[0], bool)
    return blemish.outline(fields[1], fields[best].argmax(), 0)


def learn(root, seed):
    train = load_normals(root / "train/good")
    mask = blemish.region(train)
    if mask is None:
        return lambda image, previous: previous
    return learn_region(root, train, mask, seed)


def learn_region(root, train, mask, seed):
    net = blemish.learn(train, mask, seed, damage=split)
    limits = blemish.limits_from(
        [
            blemish.peaks(score(net, mask, read(path)))
            for path in sorted(root.glob("validation/good/*.png"))
        ]
    )

    def inspect(image, previous):
        if previous.any():
            return previous
        return predict(score(net, mask, image), limits)

    return inspect


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import torch

    from .surface_indent import collect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {root.name: collect(root, generator=split) for root in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
