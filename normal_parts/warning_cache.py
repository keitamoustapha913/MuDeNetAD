"""Recompute mobile predictions and store packed masks for boundary research."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .linked_count import LinkedCount


def paths(root):
    return sorted((root / "test").glob("*/*.png"))


def pack(mask):
    return np.packbits(mask).tobytes()


def unpack(data, shape):
    if len(data) != (int(np.prod(shape)) + 7) // 8:
        raise ValueError("Wrong number of packed bytes")
    return (
        np.unpackbits(np.frombuffer(data, np.uint8), count=int(np.prod(shape)))
        .reshape(shape)
        .astype(bool)
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    model = LinkedCount.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model.route != "mobile":
        raise ValueError("Expected mobile route")
    with lzma.open(Path(sys.argv[3]), "xb") as out:
        for path in paths(root):
            out.write(pack(model.predict(read(path))))
