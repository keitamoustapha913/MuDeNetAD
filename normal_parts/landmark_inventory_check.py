"""Evaluate shared landmark alarms on real test masks without other detectors."""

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
from .landmark_support import LandmarkSupport


def check(root, seed, refine=True, *, circular=False, support=False):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=refine)
    if model is None:
        return None
    inventory = LandmarkInventory.learn(model, load_normals(root / "validation/good"))
    if inventory is None:
        return None
    if circular:
        inventory.fixed = inventory.separated
    record = {
        "count": model.count,
        "fixed": inventory.fixed,
        "agreement": inventory.agreement,
        "separated": inventory.separated,
        "refined": getattr(model, "refined", False),
    }
    learned = LandmarkSupport.learn(inventory, train, seed) if support else None
    if support:
        record["support_level"] = learned.level if learned is not None else None
    macro = []
    totals = np.zeros(3, dtype=np.int64)
    for group in ("good", "logical_anomalies"):
        details = {}
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            if learned is None:
                mask, n = inventory.predict(image)
            else:
                mask, missing, extra = learned.predict(image)
                n = model.count - missing + extra
            truth = (
                load_mask(root, group, path, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            overlap = int((mask & truth).sum())
            if truth.any():
                macro.append((int(truth.sum()), int(mask.sum()), overlap))
            totals += overlap, mask.sum(), truth.sum()
            details[path.stem] = (n, int(mask.sum()), overlap)
        record[group] = {
            "images": len(details),
            "below": sum(n < model.count for n, p, h in details.values()),
            "above": sum(n > model.count for n, p, h in details.values()),
            "localized": sum(p > 0 for n, p, h in details.values()),
            "overlapping": sum(h > 0 for n, p, h in details.values()),
        }
    if support:
        record["macro_dice"] = float(np.mean([2 * h / (g + p) for g, p, h in macro]))
    record["hits"], record["predicted"], record["foreground"] = totals.tolist()
    record["dice"] = float(2 * totals[0] / max(1, totals[1] + totals[2]))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--circular", action="store_true")
    parser.add_argument("--support", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            {
                str(s): check(
                    args.root,
                    s,
                    not args.original,
                    circular=args.circular,
                    support=args.support,
                )
                for s in (42, 7)
            },
            indent=2,
            allow_nan=False,
        )
    )
