"""Measure color-only novelty maps across products and two initializations."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cells_check import annotations
from context_density import project, select
from context_palette import field, fit, palette, sample
from context_region import RegionRule
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root):
    train = sample(read(p, 320) for p in sorted((root / "train/good").glob("*.png")))
    valid = [read(p, 320) for p in sorted((root / "validation/good").glob("*.png"))]
    paths = sorted((root / "test").glob("*/*.png"))
    test = [read(p, 320) for p in paths]
    truth = annotations(root, paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    runs = {}
    for seed in (42, 7):
        table = palette(fit(train, seed))
        held = np.stack([field(table, x) for x in valid])
        rule = RegionRule(held, False)
        peak = float(held.max())
        rows = [{}, {}]
        for k, x, m in zip(keys, test, truth, strict=True):
            f = field(table, x)
            for out, mask in zip(
                rows, [select(f, peak, rule.level), rule.predict(f)], strict=True
            ):
                if mask.any():
                    out[k] = score(project(mask, m.shape), m)
        runs[str(seed)] = [peak, rule.level, float(rule.limit), rows]
    return [
        root.name,
        {k: int(m.sum()) for k, m in zip(keys, truth, strict=True)},
        runs,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        print(json.dumps(check(Path(root)), allow_nan=False), flush=True)
