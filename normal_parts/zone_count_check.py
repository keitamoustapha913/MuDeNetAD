"""Measure the standalone count stage under exposure changes on held-out images."""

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
from .layout_prediction import choose_layout
from .zone_count import ZoneEnsemble


def stats(rows):
    h, p, t = map(sum, zip(*rows))
    scores = [2 * a / (b + c) for a, b, c in rows if c]
    return {
        "hits": h,
        "predicted": p,
        "foreground": t,
        "dice": 2 * h / (p + t),
        "mean": float(np.mean(scores)),
        "missed": scores.count(0),
        "false_alarms": sum(b > 0 and not c for _, b, c in rows),
    }


def compare(root, support, net, gains=(0.7, 0.85, 1.0, 1.15, 1.3)):
    results = {str(g): {"area": [], "network": []} for g in gains}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            truth = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            for gain in gains:
                view = cv.convertScaleAbs(image, alpha=gain)
                old = support.predict(view)[0]
                new = net.predict(support, view)[0]
                for label, mask in (("area", old), ("network", new)):
                    results[str(gain)][label].append(
                        [int((truth & mask).sum()), int(mask.sum()), int(truth.sum())]
                    )
    return {
        gain: {
            "changed": sum(
                a != b for a, b in zip(rows["area"], rows["network"], strict=True)
            ),
            **{name: stats(data) for name, data in rows.items()},
        }
        for gain, rows in results.items()
    }


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = learn_landmarks(train, seed, refine=True)
    layout = choose_layout(model, train, validation, seed)
    inventory = LandmarkInventory.learn(model, validation, fixed=layout["fixed"])
    support = LandmarkSupport.learn(inventory, train, seed)
    if support is None:
        raise ValueError("No recurring separated zones were discovered")
    net = ZoneEnsemble.learn(support, train, seed)
    return compare(root, support, net)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed), allow_nan=False))
