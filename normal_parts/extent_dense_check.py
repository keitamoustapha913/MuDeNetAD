import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_dense import calibrate, observe, outline, teachers, train
from .extent_sets import modes, proposals
from .extent_vote import report
from .five_product_audit import COUNTS
from .logical_scan_results import summarize


def check(root):
    paths = sorted(root.glob("train/good/*.png"))
    sizes = modes([proposals(read(p)) for p in paths[::8]])
    print(root, sizes, flush=True)
    if len(sizes) != 2:
        return {"sizes": sizes}
    images = []
    pairs = []
    for p in paths:
        im = read(p)
        pair = teachers(im, sizes)
        if pair is not None:
            images.append(im)
            pairs.append(pair)
    print("teachers", len(images), flush=True)
    out = {"sizes": sizes, "teachers": len(images)}
    baseline = {s: rows for n, s, k, rows in report() if n == root.name and k == 3}
    with lzma.open("normal_parts_peak_set_full.xz") as f:
        rounds = json.load(f)[root.name][1]
    for seed in (42, 7):
        model = train(images, np.stack(pairs), seed)
        val = [
            observe(read(p), model) for p in sorted(root.glob("validation/good/*.png"))
        ]
        limits = calibrate(val)
        expected, tol, threshold = limits
        print(seed, expected, tol, threshold, flush=True)
        methods = {k: {} for k in ("length", "dense", "fill", "extra")}
        prior = baseline[str(seed)]
        details = {}
        for path in sorted(root.glob("test/*/*.png")):
            image = read(path)
            shape = image.shape[:2]
            key = path.parent.name + "/" + path.stem
            record = observe(image, model)
            scores, lengths, _ = record
            details[key] = [scores.tolist(), lengths.tolist()]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            base = rounds[key][1]["presence" + str(seed)]
            assert base[0] == int(truth.sum())

            def count(mask, truth=truth):
                return [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]

            length = count(outline(shape, record, limits, model[-1], extra=False))
            dense = count(outline(shape, record, limits, model[-1]))
            methods["length"][key] = base if base[2] else length
            methods["dense"][key] = base if base[2] else dense
            methods["fill"][key] = prior[key] if prior[key][2] else dense
            methods["extra"][key] = (
                dense if scores[2] > threshold and not base[2] else prior[key]
            )
        for name, rows in methods.items():
            m = summarize(rows)
            print(name, m["logical_anomalies"], m["clean"], flush=True)
        out[str(seed)] = {
            "methods": methods,
            "details": details,
            "validation": [[v[0].tolist(), v[1].tolist()] for v in val],
        }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    results = {r.name: check(r) for r in roots}
    with lzma.open("normal_parts_extent_dense.xz", "wt") as f:
        json.dump(results, f, allow_nan=False)
