"""Measure healthy partner transfer and every proposed replacement separately."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from partner_outline import Partner, examples


def check(root, train, seed):
    model = Partner.fit(train, seed)
    if model is None:
        return None
    valid = load_normals(root / "validation/good")
    pairs = []
    for im in valid:
        if model.options(im):
            raise ValueError("Replacement triggered on a healthy validation photograph")
        result = examples(
            im.swapaxes(0, 1) if model.axis else im, model.cut, model.bright
        )
        if result is not None:
            pairs.append(result[0])
    if not pairs:
        raise ValueError("No healthy pairs to validate")
    x = np.stack(pairs)
    errors = {
        name: abs(pred - x[:, ::-1]).mean((0, 1)).tolist()
        for name, pred in [
            ("copy", x),
            ("learned", model.predict(x)),
            ("shuffled", model.predict(np.random.default_rng(42).permutation(x))),
        ]
    }
    rows = {}
    paths = sorted((root / "test").glob("*/*.png"))
    for path in paths:
        im = read(path)
        options = model.options(im)
        if options:
            group = path.parent.name
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows[group + "/" + path.stem] = {
                k: count(mask, truth) for k, mask in options.items()
            }
    return {
        "training": len(model.pairs),
        "validation": len(pairs),
        "errors": errors,
        "tested": len(paths),
        "proposals": rows,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        train = load_normals(root / "train/good")
        for seed in (42, 7):
            print(json.dumps([root.name, seed, check(root, train, seed)]), flush=True)
        del train
