"""Measure inventory learning and logical coverage from moving patches."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_patches import Discovery, bands
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from set_dependence import appearance, assess, fit, shuffled
from set_localization import conflicts, project, rule


def check(root, descriptor=appearance):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = Discovery.fit(train)
    if model is None:
        return None
    r = round((len(model.patch) // 2) * max(train.shape[1:3]) / 192)

    def extract(images):
        xy, confidence = map(np.stack, zip(*(model.locate(im) for im in images)))
        x = np.stack([descriptor(im, p, r) for im, p in zip(images, xy, strict=True)])
        return xy, confidence, x

    _, a, x = extract(train)
    _, b, v = extract(valid)
    out = {
        "count": model.count,
        "radius": r,
        "quality": model.score,
        "gap": [
            np.percentile(c[:, -2] - c[:, -1], [0, 10, 50]).tolist() for c in (a, b)
        ],
    }
    paths = [
        p
        for group in ("good", "logical_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    xy, _, q = extract([read(p) for p in paths])
    shape = train.shape[1:3]
    for seed in (42, 7):
        enc = fit(x, seed)
        control = fit(shuffled(x, 815), seed)
        settings = rule(enc(x), enc(v))
        settings["match"] = False
        flags = conflicts(enc(q), settings)
        rows = {}
        for path, loc, flag in zip(paths, xy, flags, strict=True):
            group = path.parent.name
            mask = project(shape, loc, flag, r)
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            rows[group + "/" + path.stem] = count(mask, truth)
        out[seed] = {
            "training": assess(enc(x)),
            "validation": assess(enc(v)),
            "control": assess(control(v)),
            "rule": settings,
            "logical": score(rows, "logical_anomalies"),
        }
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bands", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        print(
            json.dumps(
                [root.name, check(root, bands if args.bands else appearance)],
                allow_nan=False,
            ),
            flush=True,
        )
