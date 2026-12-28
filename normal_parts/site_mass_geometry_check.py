"""Measure discovery and occupancy separately on every collection."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_mass_geometry import Geometry, alignment
from .site_stable_mass import StableMass
from .site_visible_inventory import VisibleInventory


def summarize(rows):
    g, l, a, b, t = np.array(rows).T
    healthy, logical = g > 0, l > 0
    return {
        "healthy": int(sum(a[healthy] > 0)),
        "structural": int(sum(a[~(healthy | logical)] > 0)),
        "hits": int(sum(t[logical] > 0)),
        "mean": round(float(np.mean(200 * t[logical] / (a + b)[logical])), 3),
        "pooled": round(
            float(200 * t[logical].sum() / (a + b)[logical | healthy].sum()), 3
        ),
    }


def check(root, rotate=False, complete=False):
    def orient(image):
        return np.ascontiguousarray(np.rot90(image)) if rotate else image

    train = np.stack([orient(read(p)) for p in sorted(root.glob("train/good/*.png"))])
    validation = np.stack(
        [orient(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    )
    models = {}
    for seed in (42, 7):
        if complete:
            model = VisibleInventory.learn_from_mass(train, validation, seed)
            if model is not None:
                models[seed, "complete"] = model
            print(
                root.name,
                seed,
                "selected sites",
                0 if model is None else len(model.mass.typical),
                flush=True,
            )
            continue
        geometry = Geometry.learn(train, seed)
        if geometry is None:
            print(root.name, seed, "no population", flush=True)
            continue
        for label, centers in (
            ("initial", geometry.initial),
            ("refined", geometry.refine(train)),
            ("aligned", geometry.refine(train, borders=True)),
        ):
            model = StableMass.learn(train, centers, seed)
            models[seed, label] = model
            val = sum(model.predict(im).any() for im in validation)
            rank = alignment(validation, centers)
            print(
                root.name,
                seed,
                label,
                len(centers),
                "contrast rank",
                rank,
                "validation alarms",
                val,
                flush=True,
            )
    if not models:
        return
    records = {k: [] for k in models}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        image, truth = orient(image), orient(truth)
        for key, model in models.items():
            mask = model.predict(image)
            records[key].append(
                (
                    group == "good",
                    group == "logical_anomalies",
                    mask.sum(),
                    truth.sum(),
                    (mask & truth).sum(),
                )
            )
    for key, rows in records.items():
        print(root.name, key, summarize(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        check(root, args.rotate, args.complete)
