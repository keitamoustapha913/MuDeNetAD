"""Measure reachable defect pixels and learned damage selection across products."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_material import fit, material
from moving_repair import patches, restore
from normal_parts.area_landmarks import learn_landmarks
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from set_dependence import radius


def paint(shape, points, r, maps):
    out = np.zeros(shape, bool)
    for center, prob in zip(points, maps, strict=True):
        out |= restore(shape, center, r, prob)
    return out


def bounds(rows):
    n = sum(v[0] for v in rows)
    hit = sum(v[1] for v in rows)
    return {
        "total": n,
        "reachable": hit,
        "overlap": sum(int(v[1] > 0) for v in rows),
        "count": len(rows),
        "ceiling": 200 * hit / (n + hit),
    }


def evaluate(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    detector = learn_landmarks(train, 7, refine=True)

    def locate(images):
        return np.stack([detector.locate(im)[0] for im in images])

    points = locate(train)
    r = radius(points[:, :-1])
    k = points.shape[1] - 1
    shape = train.shape[1:3]
    x = patches(train, points, r)
    # One runner-up landmark per photo supplies the background distribution.
    x = np.concatenate([x[:, :k], np.repeat(x[:, k:], k, axis=1)], axis=1)
    v = patches(valid, locate(valid)[:, :k], r)
    paths = [
        p
        for group in ("good", "logical_anomalies", "structural_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    images = [read(p) for p in paths]
    xy = locate(images)[:, :k]
    q = patches(images, xy, r)
    footprint = material(x).astype("f")
    out = {"count": k, "radius": r, "material": int(footprint.sum())}
    methods = {}
    for seed in (42, 7):
        model = fit(x, seed, absolute=True, full=True)
        if model is not None:
            threshold = float(model(v)[0].max())
            scores, maps = model(q)
            methods[seed] = (threshold, scores, maps, {})
    reach = {
        g: {"window": [], "material": []}
        for g in ("logical_anomalies", "structural_anomalies")
    }
    for i, path in enumerate(paths):
        group = path.parent.name
        key = group + "/" + path.stem
        predictions = {}
        for seed, (threshold, scores, maps, _) in methods.items():
            selected = scores[i] > threshold
            predictions[seed] = paint(shape, xy[i, selected], r, maps[i, selected])
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        if group != "good":
            for name, template in [
                ("window", np.ones_like(footprint)),
                ("material", footprint),
            ]:
                region = paint(shape, xy[i], r, [template] * k)
                reach[group][name].append(
                    [int(truth.sum()), int((truth & region).sum())]
                )
        for seed, mask in predictions.items():
            methods[seed][-1][key] = count(mask, truth)
    out["bounds"] = {
        g: {name: bounds(rows) for name, rows in views.items()}
        for g, views in reach.items()
    }
    for seed, (threshold, _, _, rows) in methods.items():
        out[seed] = {
            "limit": threshold,
            **{g: score(rows, g) for g in [*reach, "combined"]},
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, evaluate(root)], allow_nan=False), flush=True)
