"""Measure normal-relative foreground spread for a collection."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from normal_parts.data import load_normals, read

from .learned_spread import Spread


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    test = sorted(root.glob("test/*/*.png"))
    for seed in (42, 7):
        model = Spread(train, val, seed)
        images = {}
        area = train.shape[1] * train.shape[2]
        for path in test:
            im = read(path)
            if im.shape != train.shape[1:]:
                raise ValueError("Unexpected image shape")
            images[path.parent.name + "/" + path.stem] = model.ratios(im).tolist()
        with (folder / f"{root.name}{seed}.json").open("w") as f:
            json.dump(
                {
                    "images": images,
                    "low": model.low.tolist(),
                    "mid": model.mid.tolist(),
                    "area": area,
                },
                f,
                allow_nan=False,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
