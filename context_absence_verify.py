"""Refit the joint photo review and compare with raw peak and mass proposals."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from context_absence import prepare
from context_absence_guard import ConfirmAbsence
from context_cells_check import annotations
from moving_evidence_audit import load
from normal_parts.data import read
from normal_parts.warning_cache import score


def verify(root):
    ref, bank = prepare(
        read(p, 320) for p in sorted((root / "train/good").glob("*.png"))
    )
    valid = [read(p, 320) for p in sorted((root / "validation/good").glob("*.png"))]
    models = {str(s): ConfirmAbsence(ref, bank, valid, s) for s in (42, 7)}
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {seed: {} for seed in models}
    for path in paths:
        x = read(path, 320)
        masks = {k: m.predict(x, shape) for k, m in models.items()}
        actual = annotations(root, [path])[0]
        for k, m in masks.items():
            if m.any():
                predictions[k][path.parent.name + "/" + path.stem] = score(m, actual)
    [runs] = [r for p, r in load("context_spatial_results.txt") if p == root.name]
    for k, (_, _, (_, peak, mass)) in runs.items():
        if predictions[k] != {p: v for p, v in peak.items() if p in mass}:
            raise ValueError("Different joint predictions")
        print(k, len(paths), "matched")


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]))
