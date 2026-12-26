"""Measure normal false alarms and agreement under a fixed small translation."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read, translate
from .paired_detail import DetailInspector
from .warning_cache import pack, paths, unpack


def compare(model, image, original):
    # One pixel in each direction keeps the perturbation below a feature stride.
    shifted = model.predict(translate(image, (1, -1)))
    aligned = np.zeros_like(original)
    aligned[1:, :-1] = shifted[:-1, 1:]
    return [int(original.sum()), int(aligned.sum()), int((original & aligned).sum())]


def run(root, cache, seed):
    val = load_normals(root / "validation/good")
    model = DetailInspector.learn(load_normals(root / "train/good"), val, seed)
    normal = [compare(model, im, model.predict(im)) for im in val]
    results = {}
    with lzma.open(cache / f"{seed}.bin.xz", "rb") as stream:
        for i, path in enumerate(paths(root)):
            im = read(path)
            shape = im.shape[:2]
            raw = stream.read((int(np.prod(shape)) + 7) // 8)
            original = unpack(raw, shape)
            if i % 10 == 0 and raw != pack(model.predict(im)):
                raise ValueError(f"Different prediction on {path}")
            results[path.parent.name + "/" + path.stem] = compare(model, im, original)
        if stream.read(1):
            raise ValueError("Trailing masks")
    return {"normal": normal, "images": results}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    record = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"shift_{seed}.json.xz", "xt") as f:
        json.dump(record, f)
