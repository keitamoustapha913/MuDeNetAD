"""Refit the shared model and verify original predictions before recalibration."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .masked_mosaic_check import evaluate, fit, load, reference
from .mosaic_mass import Support


def measure(model, ref, val, test, paths, root):
    support = Support(model, ref, val)
    shape = read(paths[0]).shape[:2]
    records = {}
    for path, opts in zip(paths, support.predict(test, shape), strict=True):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        records[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: [int((truth & m).sum()), int(m.sum())] for k, m in opts.items()},
        ]
    return {"images": records, "limits": support.limits}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    roots = list(map(Path, sys.argv[3:]))
    with lzma.open(f"normal_parts_masked_mosaic_{seed}.xz", "rt") as f:
        control = json.load(f)
    banks = []
    for root in roots:
        train = load(sorted((root / "train/good").glob("*.png")))
        val = load(sorted((root / "validation/good").glob("*.png")))
        paths = sorted((root / "test").glob("*/*.png"))
        banks.append((train, val, load(paths), paths))
        print(seed, root.name, flush=True)
    records = {}
    for mode in ("local", "context"):
        model = fit([bank[0] for bank in banks], seed, mode == "context")
        records[mode] = {}
        for root, (train, val, test, paths) in zip(roots, banks, strict=True):
            ref = reference(train)
            if evaluate(model, val, test, ref, paths, root) != control[mode][root.name]:
                raise ValueError("Original scores changed")
            records[mode][root.name] = measure(model, ref, val, test, paths, root)
            print(seed, mode, root.name, flush=True)
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)
