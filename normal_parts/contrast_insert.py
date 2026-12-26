"""Learn foreign textures in raw color and locally standardized brightness."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .discontinuity import SurfaceNet
from .faint_copy import copy_object, examples
from .fine_surface_check import evaluate_detector
from .matte_component import half
from .textured_insert import Insert, insert


def features(x):
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY).astype("f")
    planes = [x]
    for width in (7, 23):
        window = (width, width)
        centered = gray - cv.blur(gray, window)
        spread = np.sqrt(cv.blur(centered**2, window) + 9)
        planes.append(np.uint8((128 + 48 * centered / spread).clip(0, 255)))
    return np.dstack(planes)


class ContrastNet(SurfaceNet):
    def __init__(self, channels=3):
        super().__init__(channels + 2)

    def forward(self, x):
        # Recompute after augmentation to avoid leaking the original texture.
        x = torch.from_numpy(np.stack([features(im) for im in x.numpy()]))
        return super().forward(x)


class ContrastInsert(Insert):
    @classmethod
    def learn(cls, train, val, seed, *, rgb_only=False):
        bank = examples([half(im) for im in train])

        def damage(crop, rng):
            if bank and rng.random() < 0.5:
                return copy_object(crop, bank, rng)
            mixed, mask = insert(crop, rng)
            opacity = rng.uniform(0.08, 1)
            return np.uint8(crop * (1 - opacity) + mixed * opacity), mask

        # SurfaceNet.learn derives the channel count from RGB training data.
        with torch.random.fork_rng(devices=[]):
            network = SurfaceNet if rgb_only else ContrastNet
            net = network.learn(train, seed, steps=1200, damage=damage, clean_every=3)
        scores = np.stack([cls.peaks(net.raw(im)) for im in val])
        return cls(net, {"high": scores.max(0).tolist(), "examples": len(bank)})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = ContrastInsert.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
        rgb_only="--rgb-only" in sys.argv[4:],
    )
    record = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
