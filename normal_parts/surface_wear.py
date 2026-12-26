"""Simulate local changes in reflectance on surfaces extracted from good photos."""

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


def wear(crop, rng, level):
    light = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    rows, cols = np.where(light > level)
    if not len(rows):
        return crop, np.zeros_like(light, dtype="f")
    index = rng.integers(len(rows))
    center = (int(cols[index]), int(rows[index]))
    radius = int(rng.integers(6, len(light) // 2))
    region = cv.morphologyEx(
        np.uint8(light > level), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    patch = np.zeros_like(region)
    cv.ellipse(
        patch,
        center,
        (radius, int(rng.integers(4, radius + 1))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    target = np.float32(region & patch)
    # A scuffed patch can lose its normal highlights while keeping the ridges.
    shade = rng.uniform(0.05, 0.65)
    finish = rng.choice([rng.uniform(10, 65), rng.uniform(185, 255)])
    tint = rng.normal(0, 9, 3)
    paint = (finish + tint + shade * (light.astype("f")[..., None] - level)).clip(
        0, 255
    )
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.4, 1.3))[..., None]
    return np.uint8(crop * (1 - alpha) + paint * alpha), target


class Wear(Insert):
    @classmethod
    def learn(cls, train, val, seed):
        sample = np.stack(
            [cv.cvtColor(im[::6, ::6], cv.COLOR_BGR2GRAY) for im in train]
        )
        level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
        net = SurfaceNet.learn(
            train,
            seed,
            steps=1200,
            damage=lambda crop, rng: wear(crop, rng, level),
            clean_every=4,
        )
        scores = np.stack([cls.peaks(net.raw(im)) for im in val])
        return cls(net, {"high": scores.max(0).tolist(), "level": level})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Wear.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
