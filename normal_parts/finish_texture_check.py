import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .finish_texture import fields, fit, maps, mask, peaks
from .five_product_audit import COUNTS
from .rare_confirm_results import current


def run(root, previous):
    train = sorted(root.glob("train/good/*.png"))
    bank = np.concatenate(
        [fields(read(p))[::2, ::2].reshape(-1, 5) for p in train[::4]]
    )
    models = [fit(bank, s) for s in (42, 7)]
    val = np.array(
        [
            [peaks(f) for f in maps(models, read(p))]
            for p in sorted(root.glob("validation/good/*.png"))
        ]
    )
    limits = val.max(0)
    print(root.name, limits, flush=True)
    records = {}
    for path in sorted(root.glob("test/*/*.png")):
        key = path.parent.name + "/" + path.stem
        if all(r[key][2] for r in previous):
            continue
        image = read(path)
        shape = image.shape[:2]
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        choices = []
        for f, limit in zip(maps(models, image), limits, strict=True):
            area = mask(f, limit, shape)
            choices.append(
                [
                    peaks(f),
                    [int(truth.sum()), int((area & truth).sum()), int(area.sum())],
                ]
            )
        records[key] = choices
    for i in range(3):
        print(
            root.name,
            i,
            [(k, r[i][1]) for k, r in records.items() if r[i][1][2]][:15],
            flush=True,
        )
    return {"val": val.tolist(), "test": records}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    before = [current(s) for s in ("42", "7")]
    data = {root.name: run(root, [v[root.name] for v in before]) for root in roots}
    with lzma.open("normal_parts_finish_texture.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
