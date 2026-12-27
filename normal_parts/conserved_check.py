"""Measure stable quantities and mask projections from the pooled vocabulary."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .conserved import Conserved, encode, inputs, learn
from .data import read


def load(paths):
    return torch.stack([inputs(read(p)) for p in paths])


def evaluate(model, bank, root, encoder=encode):
    train, val, test, paths = bank
    x, v, t = [encoder(model, b) for b in (train, val, test)]
    checks = {k: Conserved(x, v, k == "single") for k in ("single", "learned")}
    rows = {}
    shape = read(paths[0]).shape[:2]
    for path, sample in zip(paths, t, strict=True):
        group = path.parent.name
        opts = {
            k + "_" + key: mask
            for k, c in checks.items()
            for key, mask in c.predict(sample, shape).items()
        }
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: [int((truth & m).sum()), int(m.sum())] for k, m in opts.items()},
        ]
    return {"images": rows, "ratios": {k: c.ratios.tolist() for k, c in checks.items()}}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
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
            r = evaluate(model, bank, root)
            records[str(seed)][root.name] = r
            print(
                seed, root.name, {k: v[:2] for k, v in r["ratios"].items()}, flush=True
            )
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)
