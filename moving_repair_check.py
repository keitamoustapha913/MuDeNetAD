"""Compare normal and partially erased training examples on every inspection."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_patches import Discovery
from moving_presence import Inventory, samples, support
from moving_repair import cutoff, fit, patches, reassess, review
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count


def check(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = Discovery.fit(train)
    if model is None:
        return None
    k = model.count
    r = round((len(model.patch) // 2) * max(train.shape[1:3]) / 192)
    points, x = samples(model, train, r)
    vp, v = samples(model, valid, r)
    shape = train.shape[1:3]
    region = support(shape, points[:, :k], r)
    out = {}
    train_crops = patches(train, points, r)
    val_crops = patches(valid, vp, r)
    paths = [
        p
        for group in ("good", "logical_anomalies", "structural_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    images = [read(p) for p in paths]
    xy, q = samples(model, images, r)
    test_crops = patches(images, xy, r)
    for seed in (42, 7):
        inspector = Inventory.learn(x, v, seed, vp, 2 * r)
        if inspector is None:
            out[seed] = None
            continue
        out[seed] = {}
        for method in ("base", "intact", "erased", "recount"):
            threshold = None
            if method == "base":
                predictions = inspector.predict(xy, q, region, r)
            elif method == "recount":
                net = fit(train_crops, seed)
                threshold = cutoff(net(val_crops)[0], vp, k, 0)
                predictions = reassess(
                    inspector, xy, q, test_crops, region, r, net, val_crops, vp
                )
            else:
                net = fit(train_crops, seed, method == "erased")
                threshold = cutoff(net(val_crops)[0], vp, k, 2 * r)
                predictions = review(
                    inspector, xy, q, test_crops, region, r, net, threshold
                )
            rows = {}
            alerts = {}
            for path, (reason, mask) in zip(paths, predictions, strict=True):
                group = path.parent.name
                truth = (
                    load_mask(root, group, path, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                key = group + "/" + path.stem
                rows[key] = count(mask, truth)
                if reason != "normal":
                    alerts[key] = [reason, *rows[key]]
            out[seed][method] = {
                "threshold": threshold,
                "logical": score(rows, "logical_anomalies"),
                "structural": score(rows, "structural_anomalies"),
                "alerts": alerts,
            }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
