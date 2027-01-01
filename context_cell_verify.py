"""Validate image-by-image inference against the two independent studies."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cell_inspector import CellInspector
from context_cells_check import annotations
from moving_evidence_audit import load
from normal_parts.data import read
from normal_parts.warning_cache import score


def verify(root):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    models = {str(seed): CellInspector(train, valid, seed) for seed in (42, 7)}
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {s: {} for s in models}
    for path in paths:
        image = read(path, 320)
        masks = {s: model.predict(image, shape) for s, model in models.items()}
        truth = annotations(root, [path])[0]
        for s, mask in masks.items():
            predictions[s][path.parent.name + "/" + path.stem] = score(mask, truth)
    [cells] = load("context_cells_results.txt")
    [pairs] = load("context_pairs_results.txt")
    for seed, rows in predictions.items():
        changes = cells[-1]["0_" + seed][1][1] | pairs[-1][seed][2][1] | cells[-2]
        reference = {k: changes.get(k, [n, 0, 0]) for k, n in cells[4].items()}
        if rows != reference:
            raise ValueError(
                [key for key, v in reference.items() if rows.get(key) != v][:10]
            )
        print(seed, len(rows), "matched")


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]))
