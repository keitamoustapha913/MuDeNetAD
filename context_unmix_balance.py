"""Refit the counter to verify the number of excess cells before trimming."""

import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells import discover
from context_cells_check import annotations, measure
from context_pairs import cells, learn, localize, scores
from context_unmix import balanced
from context_unmix_audit import audit
from moving_evidence_audit import load
from normal_parts.data import read


def guarded(root):
    def photos(paths):
        return np.stack([read(p, 320) for p in paths])

    train = photos(sorted((root / "train/good").glob("*.png")))
    valid = photos(sorted((root / "validation/good").glob("*.png")))
    layout = discover(train)
    bank = cells(train, layout)[0]
    held = cells(valid, layout)[0]
    paths = sorted((root / "test").glob("*/*.png"))
    images = photos(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    test, _, positions = cells(images, layout)
    [data] = load("context_unmix_oval.txt")
    for seed, variants in data[2].items():
        model = learn(bank, int(seed))
        flags = scores(model, test) > max(0.0, float(scores(model, held).max()))
        counts = Counter(
            keys[i] for (i, _), f in zip(positions, flags, strict=True) if f
        )
        [original] = measure(
            [localize(images, layout, positions, flags)[1]],
            annotations(root, paths),
            keys,
        )
        if original != variants[0]:
            raise ValueError("Different warnings")
        for alerts in variants[1:]:
            for key, prior in original.items():
                if not balanced(prior[2], alerts[key][2], counts[key]):
                    alerts[key] = prior
    return data


def compare(root):
    yield from audit(guarded(root))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in compare(Path(sys.argv[1])):
        print(*row)
