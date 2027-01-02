"""Recheck color warnings and length conflicts using evidence from healthy bags."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_extent import highlight
from .shared_dense_route import background
from .shared_dense_silhouette_report import report
from .shared_dense_slots import fit, grid, load_collections, partition
from .shared_dense_spans import paint
from .shared_dense_unexplained_report import refits


def coverage(root, train, model, seed):
    labels = partition(model, train)
    valid = [grid(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    extra = [grid(read(p)) for p in sorted(root.glob("train/good/*.png"))[len(train) :]]
    paths = sorted(root.glob("test/*/*.png"))
    test = [grid(read(p)) for p in paths]
    shape = read(paths[0]).shape[:2]

    def run(calibration):
        result = background(labels, train, calibration + test, len(calibration), seed)[
            len(calibration) :
        ]
        return [
            cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            for m in result
        ]

    return run(valid), run(valid + extra)


def overlap(shape, parts, widths, radius):
    a, b = [
        paint(shape, row, 0, w, round(radius * 0.85))
        for row, w in zip(parts, widths, strict=True)
    ]
    return int((a & b).sum())


def gain(shape, parts, widths, sizes, radius):
    expected = np.where(parts[:, 2] > 0, sizes[0], sizes[1])
    return overlap(shape, parts, widths, radius) - overlap(
        shape, parts, expected, radius
    )


def compare(prior, original, expanded, rows, angles, lengths, sizes, radius, held):
    shape = prior[0].shape
    parts = rows[:, :2].copy()
    parts[:, :, 5] = angles
    widths = lengths + radius // 2
    limits = [
        gain(shape, row, w, sizes, radius)
        for row, w in zip(parts[:held], widths[:held], strict=True)
        if np.isfinite(row).all()
    ]
    limit = max(0, np.quantile(limits, 0.95))
    outputs = {k: list(prior) for k in ("color", "overlap", "joint", "recheck")}
    for j, (old, coarse, updated) in enumerate(
        zip(prior, original, expanded, strict=True)
    ):
        if not old.any():
            continue
        i = held + j
        row = parts[i]
        if not np.isfinite(row).all():
            continue
        blank = np.zeros_like(old)
        if np.array_equal(old, coarse) and not updated.any():
            outputs["color"][j] = outputs["joint"][j] = outputs["recheck"][j] = blank
            early = widths[i] < sizes[0] - np.diff(sizes)[0] / 3
            if early.any() and lengths[i].min() >= 1.5 * radius and row[:, 0].min() > 0:
                outputs["recheck"][j] = highlight(
                    shape, row, angles[i], widths[i], sizes, radius
                )
        if row[0, 2] * row[1, 2] >= 0 or row[:, 0].min() <= 0:
            continue
        if widths[i].min() <= sizes.mean():
            continue
        duplicate = highlight(
            shape, row, angles[i], np.repeat(sizes[1], 2), sizes, radius
        )
        if (
            np.array_equal(old, duplicate)
            and gain(shape, row, widths[i], sizes, radius) > limit
        ):
            outputs["overlap"][j] = outputs["joint"][j] = outputs["recheck"][j] = blank
    return outputs


def evaluate(root, archives, roots, save_to=None):
    collections = load_collections(roots)
    train = collections[[p.resolve() for p in roots].index(root.resolve())]
    for run in refits(root, archives):
        seed, test, prior = run.seed, run.test, run.prior
        original, expanded = coverage(root, train, fit(collections, seed), seed)
        outputs = compare(
            prior,
            original,
            expanded,
            run.rows,
            run.angles,
            run.lengths,
            run.sizes,
            run.radius,
            run.held,
        )
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_conflict_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, outputs["recheck"], stream)
        for name, masks in outputs.items():
            changed = [
                str(p.relative_to(root))
                for p, a, b in zip(test, prior, masks, strict=True)
                if not np.array_equal(a, b)
            ]
            yield f"{root.name} {seed} {name} changed {changed}"
        yield from report(root, seed, test, {"prior": prior, **outputs})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:6]))
    root = Path(sys.argv[6])
    args = sys.argv[7:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(root, archives, roots, save_to):
        print(line, flush=True)
