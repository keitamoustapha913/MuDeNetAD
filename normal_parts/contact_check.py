"""Probe expected contacts with occupied and empty inserts on held-out normals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .contact_occupancy import ContactOccupancy, observations
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .landmark_pair import LandmarkPair
from .shared_inventory import SharedInventory


def replace(image, target, donor):
    transform = cv.getAffineTransform(donor[:3].astype("f"), target[:3].astype("f"))
    mask = np.zeros(image.shape[:2], "uint8")
    cv.fillConvexPoly(mask, np.rint(target).astype("i"), 1)
    warped = cv.warpAffine(image, transform, image.shape[1::-1])
    return np.where(mask[..., None], warped, image), mask.astype(bool)


def compare(model, pair, images):
    eligible = original = 0
    results = {"occupied": [], "empty": []}
    for image in images:
        rows = observations(image, pair.endpoints, pair.layout)
        original += int(model.predict(pair, image) is not None)
        occupied = [p for _, expected, p in rows if expected]
        empty = [p for _, expected, p in rows if not expected]
        if len(occupied) != 2 or not empty:
            continue
        eligible += 1
        for i, target in enumerate(occupied):
            neighbor = min(
                empty, key=lambda p: np.linalg.norm(p.mean(0) - target.mean(0))
            )
            for key, donor in (("occupied", occupied[1 - i]), ("empty", neighbor)):
                edited, truth = replace(image, target, donor)
                mask = model.predict(pair, edited)
                hit = 0 if mask is None else int((truth & mask).sum())
                size = 0 if mask is None else int(mask.sum())
                results[key].append(
                    (size > 0, hit > 0, 2 * hit / (size + int(truth.sum())))
                )
    stats = {"images": len(images), "original": original, "eligible": eligible}
    for key, rows in results.items():
        stats[key] = {
            "trials": len(rows),
            "alerts": sum(int(a) for a, _, _ in rows),
            "overlap": sum(int(h) for _, h, _ in rows),
            "mean_dice": float(np.mean([d for _, _, d in rows])) if rows else None,
        }
    return stats


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    shared = SharedInventory(train, seed, components=True, patch_search=True)
    inventory = LandmarkInventory.learn(shared.model, validation)
    if inventory is None or not inventory.fixed:
        raise ValueError("No stable landmark pair")
    pair = LandmarkPair.learn(inventory, train, validation, seed)
    if pair is None:
        raise ValueError("No paired layout")
    model = ContactOccupancy.learn(pair, train, validation, seed)
    if model is None:
        raise ValueError("No reliable contact model")
    return {
        "validation": model.validation,
        "control": compare(model, pair, load_normals(root / "test/good")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed)))
