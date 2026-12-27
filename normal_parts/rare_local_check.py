"""Compare global and local calibration with identical underlying models."""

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
from .rare_local import background, calibrate, segment
from .rare_patch import fit, maps, outline, peaks, samples
from .rare_patch_check import prepare


def check(root, models, table, previous):
    def collect(paths):
        return list(zip(*(maps(models, table, read(p)) for p in paths), strict=True))

    train = collect(sorted(root.glob("train/good/*.png"))[2::6])
    val = collect(sorted(root.glob("validation/good/*.png")))
    configs = []
    for prefix, t, v in zip(("mean", "42", "7"), train, val, strict=True):
        offset = background(t)
        configs.append(
            (
                prefix,
                offset,
                calibrate(v, offset),
                calibrate(v, 0),
                max(0, max(map(peaks, v))),
            )
        )
    records = {}
    for path in sorted(root.glob("test/*/*.png")):
        key = path.parent.name + "/" + path.stem
        im = read(path)
        fields = maps(models, table, im)
        shape = im.shape[:2]
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        t = int(truth.sum())
        for field, (prefix, offset, local, global_limits, ref) in zip(
            fields, configs, strict=True
        ):
            control = outline(field, ref, shape)
            if previous[prefix + "max"][key] != [
                t,
                int((truth & control).sum()),
                int(control.sum()),
            ]:
                raise ValueError(f"Original prediction changed at {root.name}/{key}")
            for tag, center, cutoff, multi in [
                ("local", offset, local, False),
                ("scales", 0, global_limits, True),
                ("joint", offset, local, True),
            ]:
                mask = segment(field, center, cutoff, shape, multi=multi)
                records.setdefault(prefix + tag, {})[key] = [
                    t,
                    int((truth & mask).sum()),
                    int(mask.sum()),
                ]
    for m, rows in records.items():
        z = summarize(rows)
        print(
            root.name,
            m,
            round(z["structural_anomalies"]["dice"], 2),
            z["structural_anomalies"]["misses"],
            z["clean"],
            flush=True,
        )
    return {"rows": records}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    banks, refs = zip(*(prepare(root) for root in roots), strict=True)
    data = samples(banks, refs)
    models = [fit(data, s) for s in (42, 7)]
    with lzma.open("normal_parts_rare_patch.xz") as f:
        previous = json.load(f)
    results = {
        r.name: check(r, models, t, previous[r.name]["rows"])
        for r, t in zip(roots, refs, strict=True)
    }
    with lzma.open("normal_parts_rare_local.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
