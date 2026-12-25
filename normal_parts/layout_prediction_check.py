"""Refit layout choices and compare predictions under normal-point controls."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import pdist

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .layout_prediction import LayoutPrediction
from .set_completion import hide_one, unmatched


def shuffle(points, rng):
    """Preserve every individual position but discard which points co-occurred."""
    return rng.permutation(points.reshape(-1, 2)).reshape(points.shape)


def evaluate(train, validation, good, seed):
    model = LayoutPrediction.fit(train, seed)
    choice = model.select(validation)
    held = model.errors(good)
    visible, target = hide_one(good)
    distance = unmatched(visible, model.slots.centers.numpy()) - target
    held["matching"] = float(np.sqrt(np.mean(np.sum(distance**2, axis=-1))))
    return {**choice, "normal_test": held, "test_deletions": len(target)}


def controls(train, validation, good, seed):
    data = train, validation, good
    results = {"original": evaluate(*data, seed)}
    for init in (11, 123, 2026):
        results[str(init)] = evaluate(*data, init)
    shuffled = [shuffle(x, np.random.default_rng(seed + j)) for j, x in enumerate(data)]
    results["shuffled"] = evaluate(*shuffled, seed)
    rotated = [x @ np.array([[0, -1], [1, 0]]) for x in data]
    results["quarter_turn"] = evaluate(*rotated, seed)
    rng = np.random.default_rng(seed)
    # Permute whole points together, never the two coordinates independently.
    unordered = [
        x[
            np.arange(len(x))[:, None],
            rng.permuted(np.tile(np.arange(x.shape[1]), (len(x), 1)), axis=1),
        ]
        for x in data
    ]
    results["reordered"] = evaluate(*unordered, seed)
    return results


def displacement(train, validation_rows, good, seed):
    """Move each normal set as a unit. Retain the original peak strengths."""
    predictor = LayoutPrediction.fit(train, seed)
    spacing = float(np.median([pdist(row).min() for row in train]))
    rng = np.random.default_rng(seed)
    validation_shift = rng.normal(size=(len(validation_rows), 1, 2)) * spacing
    test_shift = rng.normal(size=(len(good), 1, 2)) * spacing

    class Replay:
        count = train.shape[1]

        @staticmethod
        def locate(row):
            return row[:, :2], row[:, 2]

    results = {}
    for percent in (0, 10, 20, 30, 40):
        ratio = percent / 100
        rows = validation_rows.copy()
        rows[:, :, :2] += validation_shift * ratio
        previous = LandmarkInventory.learn(Replay(), rows)
        if previous is None:
            raise ValueError("Unreliable landmark count")
        selected = predictor.select(rows[:, :-1, :2])
        held = predictor.errors(good + test_shift * ratio)
        results[str(percent)] = {
            "previous": previous.fixed,
            "agreement": previous.agreement,
            **selected,
            "normal_test": held,
        }
    return results


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = learn_landmarks(train, seed, refine=True)
    if model is None:
        raise ValueError("No recurring landmarks")
    inventory = LandmarkInventory.learn(model, validation)
    if inventory is None:
        raise ValueError("Unreliable landmark count")

    def rows(images):
        return np.stack([np.column_stack(model.locate(im)) for im in images])

    training = rows(train)[:, :-1, :2]
    calibration = rows(validation)
    held = rows(load_normals(root / "test/good"))[:, :-1, :2]
    return {
        "agreement": inventory.agreement,
        "previous": inventory.fixed,
        "count": model.count,
        **controls(training, calibration[:, :-1, :2], held, seed),
        "shift": displacement(training, calibration, held, seed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(check(args.root, args.seed), indent=2, allow_nan=False))
