"""Rebuild full precision coordinate scores to isolate regional decision changes."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_coordinate_field import Field
from .shared_texture_consistency import describe


def paths(root):
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    return valid, test


def write(root, folder):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid, test = paths(root)
    model = Field((describe(read(p)) for p in train), (42, 7))
    maps = []
    shapes = []
    for path in valid + test:
        image = read(path)
        fields = model.maps(describe(image))
        maps.append([fields["net42"], fields["net7"]])
        shapes.append(image.shape[:2])
    np.savez_compressed(
        folder / f"{root.name}.npz",
        maps=np.asarray(maps),
        shapes=shapes,
        paths=[str(p.relative_to(root)) for p in valid + test],
    )


def load(root, folder):
    valid, test = paths(root)
    with np.load(folder / f"{root.name}.npz") as cache:
        if cache["paths"].tolist() != [str(p.relative_to(root)) for p in valid + test]:
            raise ValueError("Photo list changed")
        x = cache["maps"]
        return x[: len(valid)], x[len(valid) :], test, cache["shapes"][len(valid) :]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, *roots = map(Path, sys.argv[1:])
    folder.mkdir(exist_ok=True, parents=True)
    for root in roots:
        write(root, folder)
        print(root.name, flush=True)
