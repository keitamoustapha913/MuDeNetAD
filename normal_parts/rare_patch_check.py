"""Evaluate shared normal feature processing with and without learned fusion."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS
from .logical_scan_results import summarize
from .rare_patch import fit, maps, outline, peaks, samples, tables


def prepare(root):
    paths = sorted(root.glob("train/good/*.png"))
    table = tables(read(p) for p in paths[::3])
    return [read(p) for p in paths[1::6][:40]], table


def check(root, models, table):
    val = np.array(
        [
            [peaks(f) for f in maps(models, table, read(p))]
            for p in sorted(root.glob("validation/good/*.png"))
        ]
    )
    limits = np.maximum(0, np.quantile(val, [1, 0.95], axis=0))
    print(root.name, limits, flush=True)
    records = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        fields = maps(models, table, im)
        shape = im.shape[:2]
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        t = int(truth.sum())
        for method, field, thresholds in zip(
            ("mean", "42", "7"), fields, limits.T, strict=True
        ):
            for level, threshold in zip(("max", "p95"), thresholds, strict=True):
                mask = outline(field, threshold, shape)
                records.setdefault(method + level, {})[
                    path.parent.name + "/" + path.stem
                ] = [t, int((truth & mask).sum()), int(mask.sum())]
    for m, rows in records.items():
        z = summarize(rows)
        print(root.name, m, z["structural_anomalies"], z["clean"], flush=True)
    return {"validation": val.tolist(), "rows": records}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    banks, refs = zip(*(prepare(root) for root in roots), strict=True)
    print("tables ready", flush=True)
    data = samples(banks, refs)
    print("samples ready", flush=True)
    models = [fit(data, s) for s in (42, 7)]
    results = {r.name: check(r, models, t) for r, t in zip(roots, refs, strict=True)}
    with lzma.open("normal_parts_rare_patch.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
