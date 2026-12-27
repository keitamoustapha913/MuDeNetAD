"""Reproduce the support baseline and evaluate the direction of each warning."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .fine_quantities import encode, learn, load
from .signed_quantity import Signed


def measure(model, bank, root, seed, prior):
    train, val, test, paths = bank
    x, v, t = [encode(model, b, False) for b in (train, val, test)]
    check = Signed(x, v, seed)
    shape = read(paths[0]).shape[:2]
    rows = {}
    signs = {}
    for path, sample in zip(paths, t, strict=True):
        group = path.parent.name
        opts, info = check.maps(sample, shape)
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        k = group + "/" + path.stem
        rows[k] = [
            int(truth.sum()),
            {n: [int((truth & m).sum()), int(m.sum())] for n, m in opts.items()},
        ]
        if info:
            signs[k] = info
        old, ref = prior["images"][k]
        if old != rows[k][0] or ref.get("learned_support1") != rows[k][1].get(
            "base_broad"
        ):
            raise ValueError("Control changed")
    return {"images": rows, "signs": signs}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    with lzma.open("normal_parts_fine_quantities.xz", "rt") as f:
        control = json.load(f)
    banks = []
    for root in roots:
        train = load(sorted((root / "train/good").glob("*.png")))
        val = load(sorted((root / "validation/good").glob("*.png")))
        paths = sorted((root / "test").glob("*/*.png"))
        banks.append((train, val, load(paths), paths))
        print(root.name, len(train), flush=True)
    records = {}
    for seed in (42, 7):
        model = learn([bank[0] for bank in banks], seed)
        records[str(seed)] = {}
        for root, bank in zip(roots, banks, strict=True):
            r = measure(model, bank, root, seed, control[f"{seed}_early"][root.name])
            records[str(seed)][root.name] = r
            print(seed, root.name, len(r["signs"]), flush=True)
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)
