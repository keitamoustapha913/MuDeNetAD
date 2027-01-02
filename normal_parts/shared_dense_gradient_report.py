"""Compare length-specific color variation against a common healthy threshold."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_dense_gradient as gradient
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_flank import aligned
from .shared_dense_silhouette_report import report
from .shared_dense_unexplained_report import refits


def describe(path, pair):
    image = read(path)
    return [(p, e, gradient.profile(gradient.view(image, p))) for p, e in pair]


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))
    validation = sorted(root.glob("validation/good/*.png"))
    for run in refits(root, archives):
        pairs, _ = aligned(training, run)
        paths = training[: run.nt] + validation + run.test
        data = [describe(path, pair) for path, pair in zip(paths, pairs, strict=True)]
        limits, outputs = gradient.compare(data, run.nt, run.held, run.prior, run.seed)
        for end, limit in sorted(limits.items()):
            yield f"{root.name} {run.seed} length {end} limit {limit:.5f}"
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_gradient_{run.seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, run.seed, outputs["split"], stream)
        for name, masks in outputs.items():
            changed = [
                str(p.relative_to(root))
                for p, a, b in zip(run.test, run.prior, masks, strict=True)
                if not np.array_equal(a, b)
            ]
            yield f"{root.name} {run.seed} {name} changed {changed}"
        yield from report(root, run.seed, run.test, {"prior": run.prior, **outputs})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, save_to):
        print(line, flush=True)
