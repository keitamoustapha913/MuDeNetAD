"""Measure registered absence predictions with identical settings across products."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_absence import AbsenceReview, prepare
from context_cells_check import annotations
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, guard=False):
    from context_absence_guard import ConfirmAbsence

    cls = ConfirmAbsence if guard else AbsenceReview
    ref, bank = prepare(
        read(p, 320) for p in sorted((root / "train/good").glob("*.png"))
    )
    valid = [read(p, 320) for p in sorted((root / "validation/good").glob("*.png"))]
    models = {str(s): cls(ref, bank, valid, s) for s in (42, 7)}
    runs = {
        k: [m.rule.level, float(m.rule.limit), [{}, {}, {}]] for k, m in models.items()
    }
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    truth = {}
    for path in paths:
        x = read(path, 320)
        masks = {k: m.options(x, shape) for k, m in models.items()}
        actual = annotations(root, [path])[0]
        key = path.parent.name + "/" + path.stem
        truth[key] = int(actual.sum())
        for k, variants in masks.items():
            for rows, mask in zip(runs[k][-1], variants, strict=True):
                if mask.any():
                    rows[key] = score(mask, actual)
    if guard:
        return [
            root.name,
            {k: [model.limit, model.mass, runs[k][-1]] for k, model in models.items()},
        ]
    return [root.name, truth, runs]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), "--guard" in sys.argv), allow_nan=False))
