"""Test independently learned set constraints as standalone logical masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.area_landmarks import learn_landmarks
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from set_dependence import appearance, assess, fit, radius


def rule(train, val):
    n = train.shape[1]
    ids = (train[:, :, 0] > 0.5).sum(1)
    target = int(np.bincount(ids).argmax())
    deviations = np.abs((val[:, :, 0] > 0.5).sum(1) - target)
    same = (val[:, :, 1] > 0.5).sum(1)
    return {
        "count": target if 0 < target < n and not deviations.any() else None,
        "match": bool(np.isin(same, [0, n]).all() and len(np.unique(same)) == 2),
    }


def conflicts(scores, settings):
    mask = np.zeros(scores.shape[:2], bool)
    ids = scores[:, :, 0] > 0.5
    k = settings["count"]
    if k is not None:
        delta = ids.sum(1, keepdims=True) - k
        mask |= ((delta > 0) & ids) | ((delta < 0) & ~ids)
    if settings["match"]:
        match = scores[:, :, 1] > 0.5
        a = match.sum(1, keepdims=True)
        mask |= (match & (a * 2 <= match.shape[1])) | (
            ~match & (a * 2 >= match.shape[1])
        )
    return mask


def project(shape, points, flag, r):
    mask = np.zeros(shape, "B")
    for p in points[flag]:
        cv.circle(mask, tuple(np.rint(p).astype(int)), r, 1, -1)
    return mask > 0


def observations(root, detector_seed=7):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, detector_seed, refine=True)

    def locate(im):
        return model.locate(im)[0][:-1]

    pts = np.stack([locate(im) for im in train])
    r = radius(pts)
    paths = sorted((root / "validation/good").glob("*.png"))
    nval = len(paths)
    paths.extend(sorted((root / "test/good").glob("*.png")))
    paths.extend(sorted((root / "test/logical_anomalies").glob("*.png")))
    points = []
    query = []
    for p in paths:
        im = read(p)
        xy = locate(im)
        points.append(xy)
        query.append(appearance(im, xy, r))
    points = np.stack(points)
    query = np.stack(query)
    data = np.stack([appearance(im, xy, r) for im, xy in zip(train, pts, strict=True)])
    shape = train.shape[1:3]
    return data, query, points, paths, nval, shape, r


def check(root, detector_seed=7):
    data, query, points, paths, nval, shape, r = observations(root, detector_seed)
    results = {}
    for seed in (42, 7):
        results[seed] = {}
        for name, cols in [
            ("full", slice(None)),
            ("core", slice(32)),
            ("detail", slice(3, None, 4)),
        ]:
            x = data[:, :, cols]
            net = fit(x, seed)
            pred = net(query[:, :, cols])
            validation = pred[:nval]
            settings = rule(net(x), validation)
            flags = conflicts(pred[nval:], settings)
            rows = {}
            for p, xy, flag in zip(paths[nval:], points[nval:], flags, strict=True):
                mask = project(shape, xy, flag, r)
                group = p.parent.name
                truth = (
                    load_mask(root, group, p, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                rows[group + "/" + p.stem] = count(mask, truth)
            results[seed][name] = {
                "validation": assess(validation),
                "rule": settings,
                "logical": score(rows, "logical_anomalies"),
                "alerts": {k: v for k, v in rows.items() if v[2]},
            }
    return {
        "detector_seed": detector_seed,
        "radius": r,
        "items": data.shape[1],
        "results": results,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
