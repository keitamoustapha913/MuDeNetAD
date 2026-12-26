"""Transfer the texture of normal components to dim synthetic intrusions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .contrast_insert import ContrastNet
from .data import load_normals
from .discontinuity import SurfaceNet
from .fine_surface_check import evaluate_detector
from .fragment_search import FragmentSearch
from .prompt_outline import bank


def transfer(crop, tiles, rng):
    tile = tiles[rng.integers(len(tiles))]
    y, x = np.where(tile[:, :, 3] > 127)
    if not len(x):
        return crop, np.zeros(crop.shape[:2], "f")
    i = rng.integers(len(x))
    center = np.array([x[i], y[i]], float)
    transform = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(0, 360), rng.uniform(0.7, 2.0)
    )
    transform[:, 2] += rng.uniform(15, 49, 2) - center
    view = cv.warpAffine(tile, transform, crop.shape[1::-1])
    target = view[:, :, 3].astype("f") / 255
    gray = cv.cvtColor(view[:, :, :3], cv.COLOR_BGR2GRAY).astype("f")
    # Keep local surface detail when shifting the underlying material's brightness.
    detail = gray - cv.GaussianBlur(gray, (9, 9), 2)
    gain = rng.uniform(0.04, 0.27)
    shade = rng.uniform(3, 60) + gain * (gray - 125) + rng.uniform(0, 0.2) * detail
    paint = (shade[..., None] + rng.normal(0, 3, 3)).clip(0, 255)
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.3, 1.1))[..., None]
    return np.uint8((crop + alpha * (paint - crop)).clip(0, 255)), target


class ShadowTransfer(FragmentSearch):
    @classmethod
    def learn(cls, train, val, seed, *, contrast=False, steps=950):
        tiles = bank(train)
        if not tiles:
            return None
        network = ContrastNet if contrast else SurfaceNet
        with torch.random.fork_rng(devices=[]):
            net = network.learn(
                train,
                seed,
                steps=steps,
                damage=lambda crop, rng: transfer(crop, tiles, rng),
                clean_every=3,
            )
        model = cls(net, 1.0)
        for group, ims in (("val", val), ("train", train)):
            model.limits[group] = np.max(
                [model.score(im)[1] for im in ims], axis=0
            ).tolist()
        return model


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = ShadowTransfer.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
        contrast="--contrast" in sys.argv[4:],
    )
    if model is None:
        raise ValueError("No recurring bright regions")
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
