"""Audit neural stroke ranking on fresh edits and real photos."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_stroke_rank import MODES, Inspector, synth
from .shared_surface_shading import parts_for
from .shared_surface_shading_report import evaluate


def challenge(review, examples, seed):
    rows = []
    for cs, m in examples:
        masks = review.masks(cs, m.shape)
        hits = (masks & m).sum((1, 2))
        rows.append(200 * hits / (masks.sum((1, 2)) + m.sum()))
    for name, v in zip(MODES, np.stack(rows).T, strict=True):
        yield f"{seed} strokes {name} {len(v)} {np.count_nonzero(v)} {v.mean():.3f}"


def report(root, seed, review, predict, valid, audit=None):
    baseline = next(
        " ".join(line.split()[4:])
        for line in Path(f"shared_split_pairs_{seed}.txt").read_text().splitlines()
        if line.startswith(f"local {seed} {root.name} selective ")
    )
    yield from evaluate(root, seed, review, predict, baseline, audit)
    yield from challenge(review, synth(review.net, valid, seed + 2000), seed)


def run(roots, seed):
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Provide five distinct roots in evaluation order")
    paths = [sorted(r.glob("train/good/*.png")) for r in roots]
    originals = [np.stack([read(p) for p in ps[:96]]) for ps in paths]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        if not parts_for(originals[j], valid, seed):
            continue
        model = Inspector.learn(
            [v for i, v in enumerate(originals) if i != j],
            originals[j],
            valid,
            seed,
            extra=map(read, paths[j][96:]),
        )
        if model.review is None:
            raise ValueError("Missing stroke review")
        yield from report(
            root,
            seed,
            model.review,
            lambda _, image, model=model: model.base.predict(image),
            valid,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(line, flush=True)
