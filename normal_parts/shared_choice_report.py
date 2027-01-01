"""Evaluate region choice with all three networks frozen on each target."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_tally as tally
from .data import read
from .shared_choice import Selector
from .shared_pigment import Detail, sample
from .shared_pigment_report import grid, recount


def fold(root, selector):
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        opts = dict(selector.options(image))
        g = path.parent.name
        truth = (
            load_mask(root, g, path, image.shape[:2])
            if g != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for key, m in opts.items():
            rows.setdefault(key, []).append(
                (g, truth.sum(), (m & truth).sum(), m.sum())
            )
    for label, results in rows.items():
        yield label, recount(results)


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    images = [
        np.stack([read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]])
        for root in roots
    ]
    banks = [grid(ims) for ims in images]
    samples = [sample(ims, seed) for ims in images]
    for j, root in enumerate(roots):
        valid = np.stack(
            [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
        )
        prior = tally.Composition.learn(
            [x for i, x in enumerate(banks) if i != j], banks[j], grid(valid), seed
        )
        model = Detail.learn(
            [x for i, x in enumerate(samples) if i != j], images[j], valid, seed
        )
        selector = Selector.learn(
            prior, model, [x for i, x in enumerate(images) if i != j], seed
        )
        for label, values in fold(root, selector):
            yield f"{seed} {root.name} {label} {values}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_choice_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")
