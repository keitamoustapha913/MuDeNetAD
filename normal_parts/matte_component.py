"""Simulate whole-component changes of finish in their original surroundings."""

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


def matte(crop, rng, level):
    light = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    mask = cv.morphologyEx(
        np.uint8(light > level), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    choices = np.flatnonzero(stats[1:, 4] > len(crop)) + 1
    if not len(choices):
        return crop, np.zeros_like(light, dtype="f")
    selected = labels == rng.choice(choices)
    # Estimate the original illumination from the low-frequency surroundings.
    surround = light[~mask.astype(bool)]
    if not len(surround):
        return crop, np.zeros_like(light, dtype="f")
    bg = float(np.median(surround))
    gloss = rng.uniform(0.06, 0.5)
    shade = rng.uniform(-0.75, 0.75) * max(10, bg)
    surface = (
        bg
        + shade
        + gloss * (crop.astype("f") - float(np.median(light[selected])))
        + rng.normal(0, 4, 3)
    )
    target = selected.astype("f")
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.35, 1))[..., None]
    return np.uint8(crop * (1 - alpha) + surface.clip(0, 255) * alpha), target


def half(image):
    return cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)


class Matte(Insert):
    @classmethod
    def learn(cls, train, val, seed):
        images = np.stack([half(im) for im in train])
        gray = np.stack([cv.cvtColor(im[::3, ::3], cv.COLOR_BGR2GRAY) for im in images])
        level = cv.threshold(gray.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
        net = SurfaceNet.learn(
            images,
            seed,
            steps=1100,
            damage=lambda crop, rng: matte(crop, rng, level),
            clean_every=3,
        )
        scores = np.stack([cls.peaks(net.raw(half(im))) for im in val])
        return cls(net, {"high": scores.max(0).tolist(), "level": level})

    def masks(self, image):
        return {
            key: cv.resize(
                np.uint8(mask), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for key, mask in super().masks(half(image)).items()
        }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = Matte.learn(
        *(
            load_normals(args.root / group / "good")
            for group in ("train", "validation")
        ),
        args.seed,
    )
    record = evaluate_detector(args.root, model)
    with lzma.open(args.out / f"{args.seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
