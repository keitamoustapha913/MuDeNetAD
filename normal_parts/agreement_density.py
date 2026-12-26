"""Measure normal-patch likelihood in each proposed region before fusing masks."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .agreement_inspector import STARTS
from .data import load_normals, read
from .patch_density import PatchDensity
from .warning_cache import paths, unpack


def evidence(fields, mask):
    if not mask.any():
        return None
    samples = mask[::4, ::4]
    if not samples.any():
        samples = (
            cv.resize(
                np.float32(mask), fields[0].shape[::-1], interpolation=cv.INTER_AREA
            )
            > 0
        )
    return [
        [float(v.mean()), float(np.quantile(v, 0.9)), float(v.max())]
        for field in fields
        for v in [field[samples]]
    ]


def run(root, main, extra, second, seed):
    net = PatchDensity.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    result = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(folder / f"{s + offset}.bin.xz", "rb"))
            for offset in (0, 1000)
            for i, s in enumerate(STARTS)
            for folder in [second if offset else main if i < 2 else extra]
        ]
        for path in paths(root):
            im = read(path)
            shape = im.shape[:2]
            key = path.parent.name + "/" + path.stem
            masks = [
                unpack(f.read((shape[0] * shape[1] + 7) // 8), shape) for f in streams
            ]
            if not any(m.any() for m in masks):
                result[key] = [None] * 12
                continue
            fields = net.fields(im)
            result[key] = [evidence(fields, m) for m in masks]
        if any(f.read(1) for f in streams):
            raise ValueError("Unexpected trailing predictions")
    return {"limits": net.limits, "images": result}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(*map(Path, sys.argv[2:]), seed)
    with lzma.open(f"normal_parts_agreement_density_{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
