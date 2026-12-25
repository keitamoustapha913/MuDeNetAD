"""Audit inventory relationships on good, logical and structural images."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .mobile_parts import MobileInventory, radial


def continuity(model, validation, seed):
    """Shuffle instances across bags, keeping all images and appearances intact."""
    k = model.search.count
    matrix = np.stack(
        [radial(im, model.locate(im)[:k], model.radius) for im in validation]
    )
    kinds = model.types.identify(matrix)[0]

    def agreement(labels):
        counts = np.eye(len(model.types.expected))[labels].sum(1)
        return int((counts == model.types.expected).all(1).sum())

    rng = np.random.default_rng(seed)
    shuffled = [
        agreement(rng.permutation(kinds.ravel()).reshape(kinds.shape))
        for _ in range(100)
    ]
    return {
        "observed": agreement(kinds),
        "total": len(kinds),
        "shuffled_mean": float(np.mean(shuffled)),
        "shuffled_max": max(shuffled),
    }


def evaluate(model, root):
    results = {}
    counts = {True: np.zeros(3, dtype=np.int64), False: np.zeros(3, dtype=np.int64)}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        events = Counter()
        hits = predicted = 0
        dice = []
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask, event = model.predict(image)
            events[event] += 1
            truth = (
                load_mask(root, group, path, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            overlap = int((mask & truth).sum())
            hits += int(overlap > 0)
            predicted += int(mask.any())
            if truth.any():
                dice.append(2 * overlap / (int(truth.sum()) + int(mask.sum())))
            if group != "structural_anomalies":
                for typed, total in counts.items():
                    keep = typed or event != "type_shortage"
                    total += overlap * keep, int(mask.sum()) * keep, truth.sum()
        results[group] = {
            "events": dict(events),
            "localized": predicted,
            "overlapping": hits,
            "macro_dice": float(np.mean(dice)) if dice else None,
        }
    for typed, (tp, area, gt) in counts.items():
        results["logical" if typed else "no_types"] = {
            "hits": int(tp),
            "predicted": int(area),
            "foreground": int(gt),
            "dice": float(2 * tp / (area + gt)),
        }
    return results


def check(root, seed, augment=True):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    net = learn_landmarks(train, seed, refine=True)
    if net is None:
        return None
    inventory = LandmarkInventory.learn(net, validation)
    if inventory is None or inventory.fixed:
        return None
    model = MobileInventory.learn(inventory, train, validation, seed, augment=augment)
    if model is None:
        return None
    return {
        "seed": seed,
        "occlusion": augment,
        "primary_count": net.count,
        "compact_count": model.search.count,
        "expected": model.types.expected.tolist(),
        "radius": model.radius,
        "agreement": continuity(model, validation, seed),
        "results": evaluate(model, root),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-occlusion", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            check(args.root, args.seed, not args.no_occlusion),
            indent=2,
            allow_nan=False,
        )
    )
