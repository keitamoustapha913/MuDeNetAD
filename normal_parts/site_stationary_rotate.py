"""Rotate training, validation and test images together and refit the site model."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import metrics
from .site_chromatic_review import ColorReview, coherent
from .site_correspond_gate import Inventory
from .site_set import correspond
from .site_stationary_review import stationary
from .stationary import Stationary


def rotate(images):
    return np.ascontiguousarray(np.rot90(images, axes=(-3, -2)))


def run(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    _, stats = Inventory.learn(train, val, 42, return_sites=True)
    if stats[:1] != ("stationary",):
        raise ValueError("This diagnostic requires a validated stationary layout")
    centers = stats[2]
    expected = np.stack([centers[:, 1], train.shape[2] - 1 - centers[:, 0]], 1)
    train, val = rotate(train), rotate(val)
    _, stats = Inventory.learn(train, val, 42, return_sites=True)
    if stats[:1] != ("stationary",) or stats[2].shape != expected.shape:
        raise ValueError("Rotated layout was not recovered")
    delta = np.linalg.norm(correspond(expected, stats[2]) - expected, axis=1)
    print(
        "sites",
        len(delta),
        "mean/max displacement",
        delta.mean(),
        delta.max(),
        flush=True,
    )
    for seed in (42, 7):
        model = stationary(train, val, stats[2], seed)
        if model is None:
            print(seed, "occupancy rejected", flush=True)
            continue
        tint = ColorReview.learn(train, val, seed)
        structure = Stationary.learn(train, val, seed)
        print(seed, "structure", structure is not None, flush=True)
        results = [[], []]
        for path in sorted(root.glob("test/*/*.png")):
            g = path.parent.name
            raw = read(path)
            im = rotate(raw)
            warning = model.predict(im)[2] | coherent(tint.mask(im))
            extra = structure.predict(im) if structure is not None else None
            truth = (
                load_mask(root, g, path, raw.shape[:2])
                if g != "good"
                else np.zeros(raw.shape[:2], bool)
            )
            for records, mask in zip(
                results,
                [warning, warning if extra is None else warning | extra],
                strict=True,
            ):
                out = np.rot90(mask, -1)
                records.append(
                    (g, (int(truth.sum()), int((truth & out).sum()), int(out.sum())))
                )
        for name, records in zip(("occupancy", "erasure"), results, strict=True):
            for exclude in ("structural_anomalies", "logical_anomalies", ""):
                print(
                    seed,
                    name,
                    "excluding",
                    exclude,
                    metrics(
                        [(g, v) for g, v in records if g != exclude],
                        85 if exclude == "logical_anomalies" else 80,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
