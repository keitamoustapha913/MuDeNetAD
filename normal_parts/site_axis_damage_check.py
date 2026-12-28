"""Measure the added coverage of learned end damage and compare two outlines."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_inventory import Inventory
from .site_inventory_check import metrics


def check(root):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    for seed in (42, 7):
        model = Inventory.learn(train, validation, seed, unseen=True, fragment=True)
        if model is None or model.axis is None:
            print(root.name, seed, "abstain", flush=True)
            continue
        print(root.name, seed, model.axis.scale, model.axis.limit, flush=True)
        records = {}
        for path in sorted(root.glob("test/*/*.png")):
            group = path.parent.name
            image = read(path)
            prior = model.unseen.predict(image, model.model.predict(image))
            truth = (
                np.zeros_like(prior)
                if group == "good"
                else load_mask(root, group, path, prior.shape)
            )
            options = model.axis.options(model.model.mass, image, prior)
            if model.fragment is not None:
                options["single_radius"] = (
                    model.fragment.predict(
                        model.model.mass, image, prior, multiscale=False
                    )
                    if prior.any()
                    else options["axis"]
                )
                options["fragment"] = (
                    model.fragment.predict(model.model.mass, image, prior)
                    if prior.any()
                    else options["axis"]
                )
            for name, m in {"prior": prior, **options}.items():
                records.setdefault(name, []).append(
                    (group, int(m.sum()), int(truth.sum()), int((m & truth).sum()))
                )
        for name, rows in records.items():
            print(root.name, seed, name, metrics(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(args.root)
