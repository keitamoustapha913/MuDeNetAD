"""Measure what candidate generation and calibration each contribute."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_surface_shading import Inspector, collect, parts_for, response
from .shared_surface_shading_report import evaluate
from .shared_surface_shapes import ShapeReview, SplitReview, simulator


def challenge(seed, mode, review, valid):
    held = collect(valid, review.parts)
    for name in ("tear", "pit", "edge", "slit"):
        rng = np.random.default_rng(seed + 17)
        rows = []
        for role, ims in held.items():
            if role not in review.thresholds or not ims:
                continue
            images, targets = zip(
                *(simulator(name)(c, rng, name) for c in ims), strict=True
            )
            for im, y, z in zip(
                images, targets, response(review.net, images), strict=True
            ):
                out = np.zeros((len(review.modes), *y.shape), bool)
                for m, flags in review.decisions(role, im, z):
                    out[list(flags)] |= cv.resize(m.astype("f"), y.shape[::-1]) > 0.5
                rows.append(200 * (out * y).sum((1, 2)) / (out.sum((1, 2)) + y.sum()))
        if rows:
            for gate, x in zip(review.modes, np.stack(rows).T, strict=True):
                yield f"{seed} {mode} {name} {gate} {len(x)} {np.count_nonzero(x)} {x.mean():.3f}"


def run(seed, roots):
    baseline = {
        row[1]: " ".join(row[3:])
        for row in (
            line.split()
            for line in Path(f"shared_surface_shading_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if row[2] in ("calibrated", "unchanged")
    }
    if len(roots) != 5 or baseline.keys() != {r.name for r in roots}:
        raise ValueError("Provide the five product roots in evaluation order")
    paths = [sorted(root.glob("train/good/*.png")) for root in roots]
    originals = [np.stack([read(p) for p in paths_i[:96]]) for paths_i in paths]

    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        parts = parts_for(originals[j], valid, seed)
        if not parts or not collect(originals[j], parts):
            continue
        model = Inspector.learn(
            [b for i, b in enumerate(originals) if i != j],
            originals[j],
            valid,
            seed,
            extra=map(read, paths[j][96:]),
        )
        cached = {p: model.predict(read(p)) for p in sorted(root.glob("test/*/*.png"))}
        for mode in ("tear", "flat", "edge", "slit"):
            review = ShapeReview.fit(
                parts, originals[j], valid, map(read, paths[j][96:]), seed, mode
            )
            for line in evaluate(
                root,
                seed,
                review,
                lambda p, _, cache=cached: cache[p],
                baseline[root.name],
            ):
                yield f"{mode} {line}"
            yield from challenge(seed, mode, review, valid)
            if mode == "slit":
                split = SplitReview(parts, review.net, review.thresholds)
                for line in evaluate(
                    root,
                    seed,
                    split,
                    lambda p, _, cache=cached: cache[p],
                    baseline[root.name],
                ):
                    yield f"split {line}"
                yield from challenge(seed, "split", split, valid)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(int(sys.argv[1]), list(map(Path, sys.argv[2:]))):
        print(line, flush=True)
