"""Measure color and masked prediction separately on the same broad warnings."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_inventory import Inventory
from .site_inventory_check import metrics


def compare(model, review, image, prior):
    compact = model.model.compact
    learned = review.predict(compact, image, prior)
    color = prior
    if prior.sum() > compact.population.count * (3 * (len(compact.pattern) // 3)) ** 2:
        stain = model.unseen.predict(image, np.zeros_like(prior))
        if stain.any():
            color = stain
    return {
        "prior": prior,
        "learned": learned,
        "color": color,
        "combined": review.predict(compact, image, prior, model.unseen),
    }


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = Inventory.learn(
        train,
        validation,
        seed,
        patterns=True,
        presence=True,
        motion=True,
        local=True,
        partial=True,
        unseen=True,
        interior=True,
    )
    if model is None or model.interior is None:
        print(root.name, seed, "no enclosed region")
        return
    review, model.interior = model.interior, None
    rows = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        paths = sorted((root / "test" / group).glob("*.png"))
        if not paths:
            raise ValueError(f"No test photos in {root}/test/{group}")
        for path in paths:
            image = read(path)
            prior = model.predict(image)
            options = compare(model, review, image, prior)
            truth = (
                np.zeros_like(prior)
                if group == "good"
                else load_mask(root, group, path, prior.shape)
            )
            if group != "good" and not truth.any():
                raise ValueError(f"Empty annotation for {path}")
            for name, m in options.items():
                counts = (group, int(m.sum()), int(truth.sum()), int((m & truth).sum()))
                rows.setdefault(name, []).append(counts)
                if not np.array_equal(prior, m):
                    print(seed, path.stem, name, counts)
    for name, data in rows.items():
        print(root.name, seed, name, metrics(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        check(args.root, seed)
