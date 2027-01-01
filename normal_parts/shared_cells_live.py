"""Refit the single-photo inspector and compare every selected output count."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_dividers import ArrayInspector
from .warning_cache import score


def verify(root, payload, seed):
    inspector = ArrayInspector.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if inspector is None or payload is None:
        raise ValueError("Expected an eligible collection")
    pending = payload[2].copy()
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        mask = inspector.predict(image)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        n, opts = pending.pop(group + "/" + path.stem)
        if score(mask, truth) != [n, *opts.get(f"{seed}_joint", [0, 0])]:
            raise ValueError(path)
    if pending:
        raise ValueError("Incomplete coverage")
    return len(payload[2])


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    archive = {
        p: d
        for p, _, d in map(
            json.loads, Path("shared_cells.txt").read_text().splitlines()
        )
        if d
    }
    roots = {p.name: p for p in map(Path, sys.argv[1:])}
    for p, d in archive.items():
        for seed in (42, 7):
            print(p, seed, verify(roots[p], d, seed), flush=True)
