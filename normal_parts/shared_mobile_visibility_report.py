"""Evaluate local brightness normalization and texture loss on moving parts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_damage_report import study as previous
from .shared_mobile_remainder_report import summarize
from .shared_mobile_templates import Search, discover
from .shared_mobile_templates_report import gray
from .shared_mobile_visibility import checks, variants
from .shared_texture_consistency_report import add


def study(search, images, n, m, seeds):
    for title, baseline in previous(search, images, n, m, seeds):
        results = checks(search, images, n, m, int(title))
        yield (
            title,
            [
                variants(old["replace"], *new)
                for old, new in zip(baseline, results, strict=True)
            ],
        )


def run(root):
    paths = sorted(root.glob("train/good/*.png"))
    images = [gray(p) for p in paths[:40]]
    proposal = discover(images)
    if proposal is None:
        yield f"{root.name} inactive"
        return
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    images.extend(gray(p) for p in paths[40:] + valid + test)
    used = False
    for title, masks in study(
        Search(*proposal), images, len(paths), len(valid), (42, 7)
    ):
        used = True
        rows = {}
        for path, options in zip(test, masks, strict=True):
            shape = read(path).shape[:2]
            label = path.parent.name
            truth = (
                np.zeros(shape, bool)
                if label == "good"
                else load_mask(root, label, path, shape)
            )
            add(
                rows,
                label,
                truth,
                {
                    key: cv.resize(
                        v.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                    for key, v in options.items()
                },
            )
        for row in summarize(rows):
            yield f"{root.name} {title} {row}"
    if not used:
        yield f"{root.name} no pair"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in run(root):
            print(line, flush=True)
