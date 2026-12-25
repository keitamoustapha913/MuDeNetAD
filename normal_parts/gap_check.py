"""Replay gap detection with or without the learned inventory context."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .materials import compartments
from .nested import NestedInventory
from .spatial import SpatialNet, separate


def check(root, report, *, relative=False):
    if report["model"] != "Materials" or report["split"] != "all":
        raise ValueError("Expected a complete material-layout evaluation")
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    level, parts = compartments(train)
    seed = report["seed"]
    models = []
    field = SpatialNet.learn(train, seed).appearance_field(
        train, parts[0][::4, ::4].shape
    )
    for part in parts:
        if len(separate(part[::4, ::4], field)) != 1:
            continue
        discovered = NestedInventory.discover(train, part, level, seed)
        if discovered is None:
            continue
        model, samples, types = discovered
        model.fit_gap(samples, types, seed, relative=relative)
        model.calibrate_gap(validation)
        models.append(model)
    if not models:
        raise ValueError("No recurring inventory found")
    results = {}
    for key, row in report["per_image"].items():
        if row["events"] not in ([], ["unexpected_gap_color"]):
            continue
        path = Path(key + ".png")
        image = read(root / "test" / path)
        for model in models:
            pred = model.gap_damage(image) > 0
            if not pred.any():
                continue
            group = path.parent.name
            truth = (
                np.zeros_like(pred)
                if group == "good"
                else load_mask(root, group, path, pred.shape)
            )
            hits = int((pred & truth).sum())
            results[key] = {"predicted": int(pred.sum()), "hits": hits}
            break
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--relative", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            check(
                args.root, json.loads(args.report.read_text()), relative=args.relative
            ),
            indent=2,
        )
    )
