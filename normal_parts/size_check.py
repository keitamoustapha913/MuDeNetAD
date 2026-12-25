"""Refit the shared-size predictor after breaking correspondence between views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .layout import Anchors
from .palette import lookup_labels
from .shared_size import SharedSize, sizes


def measure(images, anchor, centers):
    observations = []
    for image in images:
        mask = lookup_labels(image, anchor.membership)
        area = sizes(mask, anchor.window, centers)
        if area is not None:
            observations.append(area)
    return np.asarray(observations)


def check(root, seed, trials):
    normal = load_normals(root / "train/good")
    found = Anchors.learn(normal, seed)
    if found is None:
        return {"anchors": 0}
    anchor, centers = found
    model = anchor.shared
    if model is None:
        return {"anchors": len(centers), "states": None}
    step = max(1, round(len(normal) / 45))
    areas = measure(normal[::step], anchor, centers)
    losses = [float(x) if np.isfinite(x) else None for x in model.losses]
    report = {
        "anchors": len(centers),
        "samples": len(areas),
        "states": model.count,
        "selection_losses": losses,
    }
    if model.count == 1:
        return report
    rng = np.random.default_rng(9917)
    control = []
    for _ in range(trials):
        # Keep every position's distribution intact but break its association
        # with the other positions in this particular photograph.
        independent = np.stack([rng.permutation(column) for column in areas.T], 1)
        control.append(SharedSize.learn(independent, seed).count)
    report["permuted_states"] = control
    for name, images in (
        ("train", normal),
        ("validation", load_normals(root / "validation/good")),
    ):
        values = measure(images, anchor, centers)
        observed = (
            model.identify(values) if len(values) else np.empty((0, len(centers)), int)
        )
        consistent = (observed == observed[:, :1]).all(1)
        report[name] = {
            "total": len(images),
            "usable": len(observed),
            "consistent": int(consistent.sum()),
            "by_state": np.bincount(
                observed[consistent, 0], minlength=model.count
            ).tolist(),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {p.name: check(p, args.seed, args.trials) for p in args.roots},
            allow_nan=False,
            indent=2,
        )
    )
