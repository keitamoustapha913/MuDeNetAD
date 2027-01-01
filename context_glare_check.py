"""Compare a single scale with learned multiscale brightness on the same images."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_cells_check import annotations
from context_density import project
from context_glare import BrightReview, fit, scales
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root):
    bank = torch.cat(
        [
            scales(read(p, 320)).reshape(-1, 4)[::31]
            for p in sorted((root / "train/good").glob("*.png"))
        ]
    )
    valid = [
        scales(read(p, 320)) for p in sorted((root / "validation/good").glob("*.png"))
    ]
    models = {
        str(seed): BrightReview(fit(bank, seed) if seed else None, valid)
        for seed in (0, 42, 7)
    }
    runs = {
        k: [m.peak, m.rule.level, float(m.rule.limit), [{}, {}, {}]]
        for k, m in models.items()
    }
    truth = {}
    for path in sorted((root / "test").glob("*/*.png")):
        x = scales(read(path, 320))
        options = {k: m.options(x) for k, m in models.items()}
        mask = annotations(root, [path])[0]
        key = path.parent.name + "/" + path.stem
        truth[key] = int(mask.sum())
        for k, maps in options.items():
            for rows, part in zip(runs[k][-1], maps, strict=True):
                if part.any():
                    rows[key] = score(project(part, mask.shape), mask)
    return [root.name, truth, runs]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False))
