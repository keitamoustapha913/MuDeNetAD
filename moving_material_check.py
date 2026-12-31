"""Compare damage ranking with mask area using the same decoded predictions."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_material import choose, fit, material
from moving_patches import Discovery
from moving_presence import Inventory, samples, support
from moving_repair import patches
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
    radius = round(1.5 * r)
    train_crops = patches(train, points, radius)
    val_crops = patches(valid, vp, radius)
    paths = [
        p
        for group in ("good", "logical_anomalies", "structural_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    images = [read(p) for p in paths]
    xy, q = samples(model, images, r)
    test_crops = patches(images, xy, radius)
    out = {}
    truth_rows = []
    for path in paths:
        group = path.parent.name
        truth_rows.append(
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
    for seed in (42, 7):
        inspector = Inventory.learn(x, v, seed, vp, 2 * r)
        if inspector is None:
            out[seed] = None
            continue
        out[seed] = {}
        models = {
            "relative": fit(train_crops, seed),
            "absolute": fit(train_crops, seed, absolute=True),
            "context": fit(train_crops, seed, absolute=True, full=True),
            "unrestricted": fit(
                train_crops, seed, absolute=True, full=True, restrict=False
            ),
        }
        for method in (
            "base",
            "relative",
            "absolute",
            "context",
            "unrestricted",
            "area",
        ):
            net = models.get("context" if method == "area" else method)
            predictions = (
                inspector.predict(xy, q, region, r)
                if method == "base"
                else choose(
                    inspector,
                    xy,
                    q,
                    region,
                    r,
                    net,
                    val_crops,
                    test_crops,
                    "area" if method == "area" else "rank",
                )
            )
            rows = {}
            alerts = {}
            for path, truth, (reason, mask) in zip(
                paths, truth_rows, predictions, strict=True
            ):
                group = path.parent.name
                key = group + "/" + path.stem
                rows[key] = count(mask, truth)
                if reason != "normal":
                    alerts[key] = [reason, *rows[key]]
            out[seed][method] = {
                "footprint": int(material(train_crops).sum()),
                "limit": float(net(val_crops)[0].max()) if net else None,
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
