"""Evaluate stable occupancy only where healthy center assignments are stationary."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .peak_set import discover
from .site_center_field import PopulationMap, teacher
from .site_set import Occupancy, partition
from .site_stable_mass import StableMass, histogram


def check(root):
    paths = sorted(root.glob("train/good/*.png"))
    pop = discover([read(path) for path in paths[::12]])
    if pop.separation <= 1:
        print(root.name, "no separated population", flush=True)
        return
    train = load_normals(root / "train/good")
    points = np.stack([teacher(im, pop)[: pop.count, 1:] for im in train])
    val = np.stack(
        [teacher(read(p), pop) for p in sorted(root.glob("validation/good/*.png"))]
    )
    centers = PopulationMap.learn(train.shape[1:3], pop, points, val).positions
    if centers is None:
        print(root.name, "mobile", flush=True)
        return
    labels, outside = partition(train.shape[1:3], centers)
    samples = np.stack([histogram(im, labels) for im in train])
    background = histogram(np.median(train[::8], axis=0).astype("B"), labels)
    models = {}
    for seed in (42, 7):
        models[seed, "prior"] = Occupancy.learn(train, centers, seed)
        for label in ("stable", "suppress", "both"):
            models[seed, label] = StableMass.from_counts(
                labels,
                outside,
                samples,
                background,
                seed,
                stable=label != "suppress",
                suppress=label != "stable",
            )
    records = {k: [] for k in models}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for key, model in models.items():
            mask = model.predict(image)
            if key[1] == "prior":
                mask = mask[-1]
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
        g, l, a, b, t = np.array(rows).T
        healthy, logical = g > 0, l > 0
        print(
            root.name,
            key,
            "healthy",
            sum(a[healthy] > 0),
            "structural",
            sum(a[~(healthy | logical)] > 0),
            "hits",
            sum(t[logical] > 0),
            "mean",
            np.mean(200 * t[logical] / (a + b)[logical]),
            "pooled",
            200 * t[logical].sum() / (a + b)[logical | healthy].sum(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in parser.parse_args().roots:
        check(root)
