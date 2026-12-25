"""Refit normal visual roles and compare with guarded coordinate completion."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .relative_check import evaluate
from .role_completion import RoleCompletion, patch_radius, patches, select
from .set_completion import hide_one


def rmse(model, data):
    visible, target = hide_one(data[0])
    views, _ = hide_one(data[1])
    residual = model.predict(visible, views) - target
    return float(np.mean((residual**2).sum(1)) ** 0.5)


def compare(train, calibration, good, seed, baseline):
    result = {}
    for method, appearance in (("geometry", False), ("visual", True)):
        model = RoleCompletion.fit(*train, seed, appearance=appearance)
        validation_error = rmse(model, calibration)
        choices = {
            draw: [
                level
                for level, record in levels.items()
                if select(record, validation_error)
            ]
            for draw, levels in baseline.items()
        }
        # The model translates with the visible centroid. Its residuals and
        # validation losses are identical at all common translations.
        result[method] = {
            "validation": validation_error,
            "test": rmse(model, good),
            "switch": choices,
        }
    result["deletions"] = int(np.prod(good[0].shape[:2]))
    return result


def check(root, seed):
    train = load_normals(root / "train/good")
    net = learn_landmarks(train, seed, refine=True)

    def locate(images):
        return np.stack([net.locate(im)[0][: net.count] for im in images])

    points = locate(train)
    radius = patch_radius(points, getattr(net, "radius", 3), max(train.shape[1:3]))

    def inputs(images, p=None):
        if p is None:
            p = locate(images)
        return p, np.stack(
            [patches(im, row, radius) for im, row in zip(images, p, strict=True)]
        )

    data = [
        inputs(train, points),
        inputs(load_normals(root / "validation/good")),
        inputs(load_normals(root / "test/good")),
    ]
    previous = evaluate(*(q[0] for q in data), seed)
    return {"radius": radius, **compare(*data, seed, previous), "baseline": previous}


def summary(records, draws=(501, 502, 503)):
    results = {}
    for percent in ("0", "10", "20", "30", "40"):
        rows = []
        for runs in records.values():
            for seed, record in runs.items():
                for draw in draws or (seed,):
                    key = str(draw)
                    base = record["baseline"][key][percent]
                    old = base["test"][base["selected"]]
                    row = [old]
                    for name in ("geometry", "visual"):
                        model = record[name]
                        row.append(
                            model["test"] if percent in model["switch"][key] else old
                        )
                    rows.append(row)
        values = np.array(rows)
        results[percent] = {
            **dict(
                zip(
                    ("previous", "geometry", "visual"),
                    values.mean(0).tolist(),
                    strict=True,
                )
            ),
            "improved": int((values[:, 2] < values[:, 0]).sum()),
            "tied": int((values[:, 2] == values[:, 0]).sum()),
            "worse": int((values[:, 2] > values[:, 0]).sum()),
        }
    return results


def archive(records):
    return {
        "runs": records,
        "original": summary(records, ()),
        "fresh": summary(records),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = {
        root.name: {str(s): check(root, s) for s in (42, 7)} for root in args.roots
    }
    print(json.dumps(archive(records), allow_nan=False))
