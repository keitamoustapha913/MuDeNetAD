"""Replay the neural length experiment after the frozen round-part inventory."""

import json
import lzma
import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import extent_profile
from .data import read
from .extent_sets import (
    confidence,
    consensus,
    crops,
    examples,
    learn,
    modes,
    proposals,
    repair,
)
from .five_product_audit import COUNTS
from .logical_scan_results import summarize


def inspect(root, method="sets"):
    if method == "sets":
        training, measure, fit = examples, consensus, learn
    elif method in ("profile", "tips"):
        local = method == "tips"
        training = partial(extent_profile.training, local=local)
        measure = partial(extent_profile.measure, local=local)
    else:
        raise ValueError(method)
    train = sorted(root.glob("train/good/*.png"))
    sizes = modes([proposals(read(p)) for p in train[::8]])
    print(root, sizes, flush=True)
    if len(sizes) != 2:
        return {"sizes": sizes}
    expected = np.array(sizes)
    if method != "sets":
        fit = partial(extent_profile.fit, scale=sizes[0], local=local)
    pairs = []
    for p in train:
        im = read(p)
        pair = training(crops(im, proposals(im), sizes[0]), expected)
        if pair is not None:
            pairs.append(pair)
    models = [fit(pairs, seed=s) for s in (42, 7)]

    def collect(paths):
        out = [[], []]
        for p in paths:
            im = read(p)
            view = crops(im, proposals(im), sizes[0])
            for model, bag in zip(models, out, strict=True):
                bag.append(measure(view, model, sizes[0]))
        return out

    val = collect(sorted(root.glob("validation/good/*.png")))
    with lzma.open("normal_parts_peak_set_full.xz") as source:
        prior = json.load(source)[root.name][1]
    paths = sorted(root.glob("test/*/*.png"))
    test = collect(paths)
    out = {"sizes": sizes}
    for seed, records, observations in zip((42, 7), val, test, strict=True):
        lengths = np.array(
            [sorted(r[1] for r in row[:2]) for row, _ in records if len(row) >= 2]
        )
        expected = np.median(lengths, axis=0)
        tol = np.ptp(expected) * 0.25
        print(seed, expected, tol, (abs(lengths - expected).max(1) <= tol).sum())
        scores = [confidence(record, expected, tol) for record in records]
        limits = {
            "raw": -1.0,
            "rival": 0.0,
            "calibrated": float(max(scores)),
            "quantile": float(np.quantile(scores, 0.95)),
        }
        print(limits, flush=True)
        rows = {m: {} for m in limits}
        for path, result in zip(paths, observations, strict=True):
            key = path.parent.name + "/" + path.stem
            base = prior[key][1]["presence" + str(seed)]
            if base[2]:
                for d in rows.values():
                    d[key] = base
                continue
            shape = read(path).shape[:2]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            mask = repair(shape, result[0], expected, tol)
            score = confidence(result, expected, tol)
            for mode, limit in limits.items():
                rows[mode][key] = (
                    base
                    if score <= limit
                    else [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]
                )
        for m, d in rows.items():
            print(m, summarize(d)["logical_anomalies"], summarize(d)["clean"])
        out[str(seed)] = {
            "rows": rows,
            "limits": limits,
            "expected": expected.tolist(),
            "validation": scores,
        }
    return out


def run(method="sets"):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    results = {r.name: inspect(r, method) for r in roots}
    archive = f"normal_parts_extent_{method}.xz"
    with lzma.open(archive, "wt") as f:
        json.dump(results, f, allow_nan=False)


if __name__ == "__main__":
    run()
