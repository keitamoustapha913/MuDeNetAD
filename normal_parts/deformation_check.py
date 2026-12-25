"""Measure responses to fixed shifts, shears and bends after patch registration."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .mobile_parts import MobileInventory
from .patch_break import PatchBreak, align, patches, score, vote
from .patch_deformation import learn


def evaluate(model, tiles):
    """Apply each edit to the same registered patches without a second alignment."""
    sy, sx = np.mgrid[:48, :48].astype("f") - 23.5
    results = {}
    for key, displacement in (
        ("original", 0),
        ("shift", 3),
        ("shear", sy * 0.4),
        ("bend", 6 * np.cos(sy / 7)),
    ):
        changed = np.stack(
            [
                cv.remap(
                    tile,
                    sx + 23.5 + displacement,
                    sy + 23.5,
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REFLECT,
                )
                for tile in tiles
            ]
        )
        values = score(vote(model.model, changed))
        results[key] = [
            int((values > model.limit).sum()),
            len(values),
            float(np.median(values)),
        ]
    return results


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    if landmarks is None:
        raise ValueError("No recurring primary landmarks")
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None:
        raise ValueError("No stable inventory")
    mobile = MobileInventory.learn(
        inventory, train, validation, seed, checked=True, patch_search=True
    )
    if mobile is None:
        raise ValueError("No stable mobile inventory")
    model = PatchBreak.train(
        train,
        [mobile.locate(im) for im in train],
        validation,
        [mobile.locate(im) for im in validation],
        seed,
        learner=learn,
    )
    if model is None:
        raise ValueError("No stable registered template")
    held = load_normals(root / "test/good")
    tiles, _ = align(patches(held, [mobile.locate(im) for im in held]), model.template)
    return {"limit": model.limit, "controls": evaluate(model, tiles)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed), indent=2))
