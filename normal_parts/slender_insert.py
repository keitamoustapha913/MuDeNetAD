"""Learn narrow, low-contrast textures by varying the scale of synthetic inserts."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .discontinuity import SurfaceNet
from .fine_surface_check import evaluate_detector
from .textured_insert import Insert


def slender(crop, rng):
    n = len(crop)
    y, x = np.mgrid[:n, :n].astype("f")
    angle = rng.uniform(-np.pi, np.pi)
    x -= rng.uniform(0.25, 0.75) * n
    y -= rng.uniform(0.25, 0.75) * n
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    length = rng.uniform(0.2, 0.7) * n
    radius = rng.uniform(0.04, 0.14) * n
    taper = rng.uniform(0, 0.6)
    mask = ((abs(v) < radius * (1 + taper * u / length)) & (abs(u) < length)).astype(
        "f"
    )
    step = rng.uniform(3, 10)
    phase = 2 * np.pi * (u + v * rng.uniform(-1, 1)) / step
    relief = ((1 + np.cos(phase)) / 2) ** rng.uniform(0.6, 4)
    highlights = cv.resize(rng.uniform(size=(20, 20)).astype("f"), (n, n))
    hue = rng.uniform(0.05, 1, 3)
    if rng.random() < 0.5:
        hue = np.sort(hue)
    hue = hue / hue.max()
    light = (0.2 + relief) * highlights
    paint = (rng.uniform(25, 65) + light[..., None] * hue * rng.uniform(75, 240)).clip(
        0, 255
    )
    alpha = cv.GaussianBlur(mask, (5, 5), rng.uniform(0.3, 1.1))
    return np.uint8(crop * (1 - alpha[..., None]) + paint * alpha[..., None]), mask


class Slender(Insert):
    @classmethod
    def learn(cls, train, val, seed):
        net = SurfaceNet.learn(train, seed, steps=850, damage=slender, clean_every=3)
        scores = np.stack([cls.peaks(net.raw(im)) for im in val])
        return cls(net, {"high": scores.max(0).tolist()})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Slender.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
