"""Diagnostic threshold sweep on normalized neural excess scores, never for fitting."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from masked_excess import maps
from masked_inventory import encode, inventory, patches, train, vocabulary
from masked_partition import learned
from normal_parts.data import read

BINS = 1024


def quantize(scores, limit):
    if not np.isfinite(scores).all() or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid response")
    return (
        np.ceil(scores.astype(float) * (BINS / float(limit)))
        .clip(0, 4 * BINS)
        .astype(int)
    )


def sweep(records):
    positive = np.zeros(4 * BINS + 1, np.int64)
    totals = np.zeros_like(positive)
    hits = np.zeros_like(positive)
    alarms = np.zeros_like(positive)
    for values, truth in records:
        totals += np.bincount(values.ravel(), minlength=len(totals))
        if truth.any():
            positive += np.bincount(values[truth], minlength=len(totals))
            hits[values[truth].max()] += 1
        else:
            alarms[values.max()] += 1

    def above(hist):
        return hist.sum() - hist.cumsum()

    found, predicted, overlaps, false = map(above, (positive, totals, hits, alarms))
    if not positive.sum() or not alarms.sum():
        raise ValueError("Missing either defects or healthy images")
    dice = 200 * found / (positive.sum() + predicted)

    def row(i):
        return [
            int(i),
            int(found[i]),
            int(predicted[i]),
            int(overlaps[i]),
            int(false[i]),
            float(dice[i]),
        ]

    return [
        int(positive.sum()),
        int(hits.sum()),
        int(alarms.sum()),
        row(BINS),
        row(dice.argmax()),
        row(np.where(false == 0, dice, -1).argmax()),
    ]


def inspect(root, seed):
    def bank(split):
        return torch.stack(
            [patches(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    normal = bank("train")
    centers = vocabulary(normal, seed)
    order = learned(normal, seed)

    def labels(data):
        ids = encode(data, centers)
        return ids.flatten(1)[:, order].reshape_as(ids)

    model = train(inventory(labels(normal)), seed)

    def response(data):
        return maps(model, labels(data), inverse=order.argsort())[:, 2]

    limit = float(response(bank("validation")).max())

    def records():
        for group in ("good", "logical_anomalies"):
            for path in sorted((root / "test" / group).glob("*.png")):
                image = read(path)
                field = cv.resize(response(patches(image)[None])[0], image.shape[1::-1])
                values = quantize(field, limit)
                truth = (
                    load_mask(root, group, path, image.shape[:2])
                    if group != "good"
                    else np.zeros(image.shape[:2], bool)
                )
                yield values, truth

    results = sweep(records())
    reference = next(
        r
        for m, _, r in map(
            json.loads, Path("masked_ablation_results.txt").read_text().splitlines()
        )
        if m == "learned" and r[:2] == [root.name, seed]
    )
    n, actual, hit, area, located, healthy, false, *_ = reference[-1]["excess"][
        "logical_anomalies"
    ]
    if (
        limit != reference[5][2]
        or results[:3] != [actual, n, healthy]
        or results[3][1:5] != [hit, area, located, false]
    ):
        raise ValueError("Control mismatch")
    return [root.name, seed, limit, results]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        print(json.dumps(inspect(Path(sys.argv[1]), seed), allow_nan=False), flush=True)
