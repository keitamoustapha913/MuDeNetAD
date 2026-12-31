"""Compare count violations and type exchanges with the same learned landmarks."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_patches import Discovery
from moving_presence import Inventory, samples, support
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count


def check(root, separate):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = Discovery.fit(train)
    if model is None:
        return None
    r = round((len(model.patch) // 2) * max(train.shape[1:3]) / 192)
    points, x = samples(model, train, r)
    valid_points, v = samples(model, valid, r)
    shape = train.shape[1:3]
    region = support(shape, points[:, : model.count], r)
    out = {"count": model.count, "region": int(region.sum())}
    paths = [
        p
        for group in ("good", "logical_anomalies", "structural_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    xy, q = samples(model, [read(p) for p in paths], r)
    for seed in (42, 7):
        inspector = Inventory.learn(x, v, seed, valid_points, 2 * r if separate else 0)
        if inspector is None:
            out[seed] = None
            continue
        rows = {}
        reasons = {}
        for path, (reason, mask) in zip(
            paths, inspector.predict(xy, q, region, r), strict=True
        ):
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            key = group + "/" + path.stem
            rows[key] = count(mask, truth)
            if reason != "normal":
                reasons[key] = [reason, *rows[key]]
        out[seed] = {
            "cutoff": inspector.cutoff,
            "rule": inspector.settings,
            "logical": score(rows, "logical_anomalies"),
            "alerts": reasons,
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        print(
            json.dumps([root.name, check(root, args.separate)], allow_nan=False),
            flush=True,
        )
