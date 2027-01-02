"""Save calibrated experimental mobile masks for pixel-level comparisons."""

import lzma
import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_dense_corruption import study
from .shared_dense_cutout import refine
from .shared_dense_extent import compare
from .shared_dense_mobile_report import evaluate
from .shared_dense_slots import load_collections
from .shared_dense_spans import evaluate_spans


def write_masks(root, seed, masks, stream):
    for path, mask in zip(sorted(root.glob("test/*/*.png")), masks, strict=True):
        key = path.relative_to(root).as_posix()
        stream.write(f"{root.name} {seed} {key} {np.packbits(mask).tobytes().hex()}\n")


def capture(*args, root, seed, stream):
    for name, masks in compare(*args):
        if name.split()[0] == "extent_calibrated":
            write_masks(root, seed, masks, stream)
        yield name, masks


def export(roots, seed, stream):
    cols = load_collections(roots)
    for root, train in zip(roots, cols, strict=True):
        extra = sorted(root.glob("train/good/*.png"))[len(train) :]
        record = partial(capture, root=root, seed=seed, stream=stream)
        yield from evaluate(
            root,
            cols,
            train,
            partial(study, extra=extra, refine=refine),
            seeds=(seed,),
            extension=partial(evaluate_spans, extent=record),
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    with lzma.open(sys.argv[2], "xt") as stream:
        for line in export(list(map(Path, sys.argv[3:])), int(sys.argv[1]), stream):
            print(line, flush=True)
