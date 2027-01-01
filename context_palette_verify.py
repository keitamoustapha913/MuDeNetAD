"""Refit the color review and check the joint decision on each photograph."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from context_cells_check import annotations
from context_palette import PaletteReview
from context_palette_audit import records
from moving_evidence_audit import baseline, load
from normal_parts.data import read
from normal_parts.warning_cache import score


def verify(root):
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    runs = records(load("context_palette_results.txt"), truth)
    train, valid = [
        [read(p, 320) for p in sorted((root / group / "good").glob("*.png"))]
        for group in ("train", "validation")
    ]
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    models = {s: PaletteReview(train, valid, s) for s in (42, 7)}
    rows = {s: {} for s in models}
    for path in paths:
        x = read(path, 320)
        masks = {s: m.predict(x, shape) for s, m in models.items()}
        actual = annotations(root, [path])[0]
        for s, mask in masks.items():
            rows[s][path.parent.name + "/" + path.stem] = score(mask, actual)
    for s, items in rows.items():
        if items != runs[f"{s}_joint"][root.name]:
            raise ValueError(f"Unexpected counts for {root.name} at seed {s}")
        print(root.name, s, len(items), "matched", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        verify(Path(root))
