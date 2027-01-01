"""Evaluate hidden-region expectation and real pixel localization separately."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from masked_inventory import (
    encode,
    fields,
    inventory,
    patches,
    train,
    validation,
    vocabulary,
)
from normal_parts.data import read
from normal_parts.live_evaluate import report
from normal_parts.warning_cache import score

NAMES = ("site", "context", "difference")


def check(
    root,
    seed,
    *,
    names=NAMES,
    measure=fields,
    segment=None,
    partition=None,
    fit_measure=None,
):
    def bank(split):
        return torch.stack(
            [patches(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    normal = bank("train")
    centers = vocabulary(normal, seed)
    order = partition(normal, seed) if partition else None

    def labels(data):
        ids = encode(data, centers)
        return ids if order is None else ids.flatten(1)[:, order].reshape_as(ids)

    training = labels(normal)
    if fit_measure is not None:
        measure = fit_measure(training)
    if order is not None:
        from functools import partial

        measure = partial(measure, inverse=order.argsort())
    model = train(inventory(training), seed)
    valid = labels(bank("validation"))
    diagnostics = validation(model, valid)
    calibration = measure(model, valid)
    limits = calibration.max((0, 2, 3))
    policy = segment(calibration) if segment else None
    records = {k: {} for k in names}
    peaks = {k: {} for k in names}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        key = path.parent.name + "/" + path.stem
        maps = measure(model, labels(patches(image)[None]))[0]
        masks = (
            policy(maps, image.shape[:2])
            if policy
            else [
                cv.resize(f, image.shape[1::-1]) > limit
                for f, limit in zip(maps, limits, strict=True)
            ]
        )
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for name, f, mask in zip(names, maps, masks, strict=True):
            records[name][key] = score(mask, truth)
            _, _, _, (x, y) = cv.minMaxLoc(cv.resize(f, image.shape[1::-1]))
            peaks[name][key] = int(truth[y, x])
    summary = {}
    for name in names:
        metrics = report({root.name: records[name]})["all"]
        summary[name] = {
            g: [
                v["count"],
                v["actual_pixels"],
                v["correct_pixels"],
                v["predicted_pixels"],
                v["overlap"],
                v["healthy"],
                v["healthy_alarms"],
                v["mean"],
                sum(
                    hit
                    for k, hit in peaks[name].items()
                    if g == "combined" or k.startswith(g + "/")
                ),
            ]
            for g, v in metrics.items()
        }
    return [
        root.name,
        seed,
        len(normal),
        len(valid),
        diagnostics,
        limits.tolist(),
        summary,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        print(json.dumps(check(root, int(sys.argv[1])), allow_nan=False), flush=True)
