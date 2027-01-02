"""Refit normal inventory models and compare independent prefix alignment."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_dense_prefix as prefix
from .shared_dense_archive import write_masks
from .shared_dense_silhouette_report import report
from .shared_dense_unexplained_report import refits


def axes(training, run):
    ref = prefix.reference(training[: run.nt], run.rows[: run.nt], run.angles[: run.nt])
    poses, strips = prefix.fields(run.full, run.rows, ref)
    ends = (run.sizes - run.radius // 2) * 2
    scores = prefix.occupancy(strips, run.lengths, ends, run.seed, run.nt)
    lengths = (scores - 0.5).cumsum(-1).argmax(-1) + 1
    profile = np.median(strips[: run.nt, :, 2:35, 25:60], (0, 1, 3)).astype("B")
    return poses, lengths, ends, profile


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))
    for run in refits(root, archives):
        poses, lengths, ends, profile = axes(training, run)
        outputs = prefix.compare(
            run.prior,
            run.rows,
            run.angles,
            run.lengths,
            poses,
            lengths,
            ends,
            run.radius,
            run.held,
            run.full,
            profile,
        )
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_prefix_{run.seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, run.seed, outputs["refined"], stream)
        yield f"{root.name} {run.seed} ends {ends.tolist()} quality {np.quantile(poses[: run.held, :, 0], 0.25):.6f} paired {np.quantile(poses[: run.held, :, 0].min(1), 0.25):.6f}"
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
