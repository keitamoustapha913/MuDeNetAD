"""Reproduce consistency scores using only healthy photographs for fitting."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .site_contour import ContourPair


def evaluate(root, train, val, seed):
    model = ContourPair.learn(train, val, seed)
    if model is None:
        raise ValueError("No reliable pair")
    scores = {
        p.parent.name + "/" + p.stem: list(model.measure(read(p)))
        for p in sorted(root.glob("test/*/*.png"))
    }
    return [model.validation, scores]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    with lzma.open("normal_parts_site_contour.xz") as f:
        data = json.load(f)[root.name]
    for s, record in data.items():
        if evaluate(root, train, val, int(s)) != record:
            raise ValueError("Different contour estimates")
        print(s, len(record[1]), "verified", flush=True)
