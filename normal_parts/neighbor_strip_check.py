"""Fit normal separator models and count real logical overlap at fixed thresholds."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .neighbor_strip import (
    calibrate,
    discover,
    fit,
    gray,
    profiles,
    project,
    scores,
    support,
)


def check(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    val = load_normals(root / "validation/good")
    inv = LandmarkInventory.learn(model, val)
    if inv is None or not inv.fixed:
        return {}
    images = [gray(im) for im in train[:: max(1, len(train) // 100)]]
    del train
    template = np.median(images, axis=0).astype("uint8")
    strips = discover(template, inv.centers)

    def observe(im):
        return profiles(im, template, strips)

    x = np.stack([observe(im)[0] for im in images])
    v = np.stack([observe(gray(im))[0] for im in val])
    widths = support(x)
    paths = [
        p
        for group in ("good", "logical_anomalies")
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    test, delta = map(
        np.stack, zip(*(observe(gray(read(p))) for p in paths), strict=True)
    )
    out = {}
    learned = fit(x, seed)
    shuffled = fit(x, seed, True)
    intensity = scores(test, None)[:, :, 0]
    weak = intensity < scores(v, None)[:, :, 0].min(0)
    for mode, net in [
        ("contrast", None),
        ("learned", learned),
        ("shuffled", shuffled),
        ("negative", learned),
        ("confirmed", learned),
        ("shuffled_confirmed", shuffled),
        ("weak", None),
    ]:
        held = scores(v, net)
        limit = calibrate(held)
        response = scores(test, net)[:, :, 0]
        flags = response < limit
        if mode in ("negative", "confirmed", "shuffled_confirmed"):
            flags &= response < 0
        if mode in ("confirmed", "shuffled_confirmed"):
            flags &= weak
        if mode == "weak":
            flags = weak
        rows = {}
        for path, shift, drop in zip(paths, delta, flags, strict=True):
            if not drop.any():
                continue
            mask = project(template.shape, strips, widths, shift, drop)
            group = path.parent.name
            truth = (
                load_mask(root, group, path, template.shape)
                if group != "good"
                else np.zeros(template.shape, bool)
            )
            rows[group + "/" + path.stem] = [
                int(truth.sum()),
                int((truth & mask).sum()),
                int(mask.sum()),
                np.flatnonzero(drop).tolist(),
            ]
        out[mode] = {
            "low": held[:, :, 0].min(0).tolist(),
            "high": np.quantile(held[:, :, 1:].max(-1), 0.95, axis=0).tolist(),
            "images": rows,
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: check(r, args.seed) for r in args.roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )
