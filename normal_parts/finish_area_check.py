"""Repeat the previous texture model and independently calibrate the largest region."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_mass_results import read as archive
from .finish_area import expand, regions
from .finish_texture import fields, fit, maps, peaks
from .five_product_audit import COUNTS


def run(root, old):
    train = sorted(root.glob("train/good/*.png"))
    bank = np.concatenate(
        [fields(read(p))[::2, ::2].reshape(-1, 5) for p in train[::4]]
    )
    models = [fit(bank, s) for s in (42, 7)]
    limits = np.max(old["val"], axis=0)[1:]
    valid = []
    for i, p in enumerate(train):
        if i % 4 == 0:
            continue
        valid.append(
            [
                [regions(f, t)[0], peaks(f)[-1]]
                for f, t in zip(maps(models, read(p))[1:], limits, strict=True)
            ]
        )
    cut = np.max(valid, axis=0)
    print(root.name, cut, flush=True)
    records = {}
    for key, rows in old["test"].items():
        p = root / "test" / (key + ".png")
        im = read(p)
        shape = im.shape[:2]
        truth = (
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
        )
        choices = []
        for i, (f, t) in enumerate(zip(maps(models, im)[1:], limits, strict=True)):
            if peaks(f) != rows[i + 1][0]:
                raise ValueError("Different prediction")
            area, blob, support = regions(f, t)
            score = peaks(f)[-1]
            results = []
            for region, radius in [(blob, 2), (blob, 4), (support, 2)]:
                mask = expand(region, shape, radius)
                results.append(
                    [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]
                )
            choices.append(
                [area, score, results, int(support.sum()) if support is not None else 0]
            )
            if area > cut[i, 0]:
                print(root.name, i, key, area, round(score, 2), results, flush=True)
        records[key] = choices
    return {"held": valid, "test": records}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    previous = archive("finish_texture")
    data = {root.name: run(root, previous[root.name]) for root in roots}
    with lzma.open("normal_parts_finish_area.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
