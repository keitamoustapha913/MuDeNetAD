"""Refit the mobile count networks and record weak detections and free-space masks."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .free_space import FreeSpace
from .logical_scan_check import count
from .mobile_parts import movement_region
from .mobile_scan import fit_density, masses, response, stable, train_centers
from .residual_inventory import ResidualInventory
from .role_vacancy_check import GROUPS


def run(root, seed, cache=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    detector = None
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = cache
    radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
    points = rows["train"][:, :-1, :2]
    region = movement_region(train, points, radius, seed)
    if region is None:
        return None
    net = fit_density(train, points, seed, region, radius)
    if net is None:
        return None
    values = masses(net, val, region)
    index = stable(values)
    center = train_centers(train, points, seed)
    n = points.shape[1]
    held = response(center, val, n)
    space = FreeSpace.learn(train, SimpleNamespace(region=region, radius=radius), seed)
    if space is None:
        return None
    limits = [
        float(rows["val"][:, -2, 2].min()),
        *held.min(0).tolist(),
        int(values[:, index].min()),
        float(np.quantile(values[:, index], 0.05)),
    ]
    scan = SimpleNamespace(
        texture=net,
        index=index,
        region=region,
        center=center,
        count=n,
        limits=limits,
        space=space,
    )
    model = ResidualInventory.learn(scan, detector, val, rows["val"])
    if model is None:
        return None
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            im = read(path)
            row = locate(im) if cache is None else cache[group][i]
            measured = model.evaluate(im, row)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            proposal = (
                [*measured, count(space.predict(im), truth)]
                if measured is not None
                else None
            )
            images[group + "/" + path.stem] = [int(truth.sum()), proposal]
    return {
        "radius": model.radius,
        "minimum": model.minimum,
        "limits": limits,
        "index": index,
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
