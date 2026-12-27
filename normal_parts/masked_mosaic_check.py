"""Train on pooled normal collections. Compare identical weights across all products."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .masked_mosaic import fit, masks, patches, reference, scores, strengths


def load(paths):
    return torch.stack([patches(read(p)) for p in paths])


def evaluate(model, val, test, ref, paths, root):
    control = scores(model, val, ref)
    shuffled = scores(model, val, ref, True)
    # Compare exactly the same normal patches using mismatched distant context.
    effects = (shuffled[:, 1] - control[:, 1]).mean((1, 2))
    limits = strengths(control).amax((0, 2, 3))
    shape = read(paths[0]).shape[:2]
    predictions = masks(scores(model, test, ref), limits, shape)
    rows = {}
    for path, opts in zip(paths, predictions, strict=True):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        if opts:
            opts["either"] = np.logical_or.reduce(list(opts.values()))
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: [int((truth & m).sum()), int(m.sum())] for k, m in opts.items()},
        ]
    return {"images": rows, "limits": limits.tolist(), "effect": effects.tolist()}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[3:]))
    banks = []
    for root in roots:
        train = load(sorted((root / "train/good").glob("*.png")))
        val = load(sorted((root / "validation/good").glob("*.png")))
        paths = sorted((root / "test").glob("*/*.png"))
        banks.append((train, val, load(paths), paths))
        print(root.name, len(train), len(val), len(paths), flush=True)
    records = {}
    for mode in ("local", "context"):
        model = fit([bank[0] for bank in banks], int(sys.argv[2]), mode == "context")
        records[mode] = {}
        for root, (train, val, test, paths) in zip(roots, banks, strict=True):
            record = evaluate(model, val, test, reference(train), paths, root)
            records[mode][root.name] = record
            print(
                mode, root.name, record["limits"], np.mean(record["effect"]), flush=True
            )
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)
