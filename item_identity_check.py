"""Compare local patch identity against the object and its inventory peers."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from inventory_surface import describe, fit_types, surface_features
from item_identity_map import disagreement, expected, fit_patch, project
from localization_metrics import load_mask
from normal_parts import item_detail
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from tile_expectation import select


def evaluate(root, train, cell, params):
    bank, frames = item_detail.crops(train, cell, params)
    n = params[0]
    x = describe(bank, n)
    if not np.isfinite(frames).all() or fit_types(x, 42) is None:
        return None
    valid = load_normals(root / "validation/good")
    paths = sorted((root / "test").glob("*/*.png"))
    shape = train.shape[1:3]
    queries, poses = item_detail.crops(
        np.concatenate([valid, np.stack([read(p) for p in paths])]), cell, params
    )
    if not np.isfinite(poses[: len(valid)]).all():
        return None
    inner = describe(bank, n, 50)
    ref, points = surface_features(bank)
    qry, _ = surface_features(queries)
    q = np.concatenate([describe(queries, n, r) for r in [100, 50]], 2)
    result = {}
    for seed in [42, 7]:
        _, number, classify = fit_types(x, seed, inner)
        labels = classify(np.concatenate([x, inner], 2)).ravel() > 0
        predict = fit_patch(ref, labels, seed)
        logits = predict(qry)
        own = classify(q)
        stats = {}
        for name, ids in [("self", own > 0), ("peers", expected(own, number))]:
            fields = disagreement(logits, ids.ravel(), points).reshape(-1, n, 48, 48)
            calibration = fields[: len(valid)]
            finite = calibration[np.isfinite(calibration)]
            limit = float(finite.max())
            grow = float(np.quantile(finite, 0.995))
            alerts = {}
            peak_hits = []
            for path, field, frame in zip(
                paths, fields[len(valid) :], poses[len(valid) :], strict=True
            ):
                key = path.parent.name + "/" + path.stem
                if not np.isfinite(frame).all():
                    continue
                mask = np.zeros(shape, bool)
                for f, t in zip(field, frame, strict=True):
                    if f.max() > limit:
                        mask |= project(select(f, limit, grow), t, shape)
                if not mask.any() and path.parent.name == "good":
                    continue
                truth = (
                    load_mask(root, path.parent.name, path, shape)
                    if path.parent.name != "good"
                    else np.zeros(shape, bool)
                )
                if mask.any():
                    alerts[key] = count(mask, truth)
                i, y, z = np.unravel_index(field.argmax(), field.shape)
                px, py = np.rint(frame[i] @ np.array([z * 4 / 3, y * 4 / 3, 1])).astype(
                    int
                )
                if 0 <= py < shape[0] and 0 <= px < shape[1] and truth[py, px]:
                    peak_hits.append(key)
            stats[name] = {
                "limit": limit,
                "grow": grow,
                "peak_hits": peak_hits,
                "alerts": alerts,
            }
        result[seed] = stats
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        train = load_normals(root / "train/good")
        rows = [evaluate(root, train, c, p) for c, p in item_detail.discover(train)]
        print(json.dumps([root.name, rows], allow_nan=False), flush=True)
        del train
