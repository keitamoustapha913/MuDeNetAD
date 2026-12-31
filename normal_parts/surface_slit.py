"""Simulate curved splits with independently illuminated lips on healthy patches."""

import cv2 as cv
import numpy as np

from . import blemish
from .data import load_normals, read


def split(patch, other, rng):
    n = len(patch)
    y, x = (
        np.indices((n, n), dtype="f") - rng.uniform(0.3, 0.7, (2, 1, 1)).astype("f") * n
    )
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.float32([np.cos(angle), np.sin(angle)])
    length = rng.uniform(0.1, 0.43) * n
    width = rng.uniform(0.9, length * 0.45)
    u = (x * c + y * s) / length
    bend = cv.resize(
        rng.standard_normal((1, 10)).astype("f"), (n, 1), interpolation=cv.INTER_CUBIC
    )
    wobble = cv.remap(bend, (u + 1) * ((n - 1) / 2), np.zeros_like(u), cv.INTER_LINEAR)
    v = (
        y * c
        - x * s
        + rng.uniform(-0.4, 0.4) * length * u**2
        + wobble * rng.uniform(0, 1.8)
    )
    radius = width * np.maximum(0, 1 - u * u) ** rng.uniform(0.4, 1.5)
    inside = (abs(v) < radius).astype("f")
    rim = np.exp(-(((v - radius) / (0.8 + width * 0.25)) ** 2)) * np.maximum(
        0, 1 - u * u
    )
    fill = patch.astype("f") * rng.uniform(0.18, 0.8) + rng.uniform(-20, 20, 3)
    if rng.random() < 0.4:
        fill = patch.mean((0, 1)) + rng.uniform(-60, 100, 3)
    diff = (fill - patch) * inside[..., None] + rim[..., None] * rng.uniform(12, 120)
    blur = cv.GaussianBlur(diff, (9, 9), rng.uniform(0.45, 1.8))
    return np.uint8(np.clip(patch + blur, 0, 255)), np.maximum(inside, rim).astype("f")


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
