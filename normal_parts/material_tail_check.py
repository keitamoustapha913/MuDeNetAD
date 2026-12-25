"""Compare peak and cumulative patch excess with and without learned subdivisions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .material_tail import MaterialTail
from .mixture_check import discover


def controls(train, validation, images, masks):
    peak, total = set(), set()
    reports = []
    outlines = {}
    for region in masks:
        model = MaterialTail.learn(train, validation, region)
        if model is None:
            continue
        reports.append(model.report())
        limit = np.maximum.reduce(
            [model.measure(im).max(0) for batch in (train, validation) for im in batch]
        )
        for key, image in images.items():
            values = model.measure(image)
            if (values.max(0) > limit).any():
                peak.add(key)
            if (values.sum(0) > model.ceiling).any():
                total.add(key)
                mask = model.predict(image)
                if mask is not None:
                    outlines.setdefault(key, mask)
    return reports, {"peak": peak, "total": total}, outlines


def compare(root, baseline, train, validation, masks):
    images = {k: read(root / "test" / (k + ".png")) for k in baseline["counts"]}
    masks = list(masks)
    if not masks:
        raise ValueError("No learned material subdivisions")
    result = {}
    for label, regions in (
        ("separate", masks),
        ("pooled", [np.logical_or.reduce(masks)]),
    ):
        reports, alarms, outlines = controls(train, validation, images, regions)
        alarms["localized"] = outlines.keys()
        silent = {k for k, row in baseline["counts"].items() if row[1] == 0}
        counts = {}
        for key in sorted(silent.intersection(outlines)):
            prediction = outlines[key]
            path = root / "test" / (key + ".png")
            truth = (
                np.zeros_like(prediction)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, prediction.shape)
            )
            counts[key] = [
                int((truth & prediction).sum()),
                int(prediction.sum()),
                int(truth.sum()),
            ]
        result[label] = {
            "models": reports,
            "alarms": {
                name: {"all": sorted(keys), "silent": sorted(silent.intersection(keys))}
                for name, keys in alarms.items()
            },
            "counts": counts,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    data = json.loads(args.baseline.read_text())["runs"][args.root.name]
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    print(
        json.dumps(
            {
                seed: compare(
                    args.root,
                    record,
                    train,
                    validation,
                    discover(train, validation, int(seed)),
                )
                for seed, record in data.items()
            },
            allow_nan=False,
        )
    )
