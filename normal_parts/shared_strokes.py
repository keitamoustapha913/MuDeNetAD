"""Measure one frozen stroke segmenter on every collection without routing."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_filaments import Filaments, threadtrain
from .shared_pigment_report import recount


def evaluate(model, root):
    rows = {key: [] for key in ("peak", "strong", "local", "complete")}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        empty = np.zeros(image.shape[:2], bool)
        masks = model.options(image, empty)
        group = path.parent.name
        truth = empty if group == "good" else load_mask(root, group, path, empty.shape)
        for key, row in rows.items():
            mask = masks[key]
            row.append((group, truth.sum(), (mask & truth).sum(), mask.sum()))
    for key, row in rows.items():
        misses = [
            sum(1 for g, a, h, p in row if g == kind and p and not h)
            for kind in ("logical_anomalies", "structural_anomalies")
        ]
        yield f"{key} {recount(row)} {misses[0]} {misses[1]}"


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    banks = [
        [read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]]
        for root in roots
    ]
    if any(len(bank) != 96 for bank in banks):
        raise ValueError("Need 96 healthy images per collection")
    net = threadtrain([im for bank in banks for im in bank], seed).eval()
    for root, bank in zip(roots, banks, strict=True):
        valid = [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
        model = Filaments.calibrate(net, bank, valid)
        for line in evaluate(model, root):
            yield f"{seed} {root.name} {line}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_strokes_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")
