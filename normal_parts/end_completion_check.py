"""Refit normal support and compare projected component ends on all raw chip alarms."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .end_completion import EndCompletion, align, contrast, targets
from .landmark_inventory import LandmarkInventory
from .landmark_support import LandmarkSupport
from .layout_prediction import choose_layout
from .zone_chip import ZoneChip, parts, response
from .zone_contrast import ZoneContrast


def averages_by_side(train):
    summaries = []
    for batch in (train, train[:, :, ::-1]):
        aligned, edge = align(batch)
        group = aligned[edge >= 40]
        if not len(group):
            raise ValueError("Missing normal end orientation")
        summaries.append(targets(group).mean(0, dtype=np.float32))
    return np.stack(summaries)


def validation_scores(model, values, averages):
    aligned, edge = align(np.concatenate([values, values[:, :, ::-1]]))
    sides = np.repeat([0, 1], len(values))[edge >= 40]
    aligned = aligned[edge >= 40]
    truth = targets(aligned)
    valid = truth.any((1, 2))
    truth = truth[valid]
    aligned = aligned[valid]
    if not len(truth):
        return {"samples": 0}

    def dice(prob):
        pred = np.broadcast_to(prob, truth.shape) > 0.16
        return float(
            np.mean(
                2 * (pred & truth).sum((1, 2)) / (pred.sum((1, 2)) + truth.sum((1, 2)))
            )
        )

    return {
        "samples": len(truth),
        "mean_shape": dice(model.average),
        "by_side": dice(averages[sides[valid]]),
        "learned": dice(model.predict(aligned)),
        "permuted": dice(model.predict(np.roll(aligned, 1, axis=0))),
    }


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    layout = choose_layout(detector, train, validation, seed)
    inventory = LandmarkInventory.learn(detector, validation, fixed=layout["fixed"])
    support = LandmarkSupport.learn(inventory, train, seed)
    if support is None:
        raise ValueError("No recurring separated zones")
    boxes = [
        cv.boundingRect(np.uint8(support.zones == idx + 1))
        for idx in range(detector.count)
    ]
    zone = ZoneContrast.learn(train, boxes)
    chip = ZoneChip.learn(zone, train, validation, seed)
    if chip is None:
        raise ValueError("No widened end detected")

    def collect(images):
        return contrast(
            np.stack([t for im in images for t, _ in parts(zone, im)]), zone.channels
        )

    examples = collect(train[::3])
    model = EndCompletion.fit(examples, seed)
    averages = averages_by_side(examples)
    held = validation_scores(model, collect(validation), averages)
    counts = {}
    images = 0
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            images += 1
            im = read(path)
            old = chip.predict(im)
            if old is None:
                continue
            _, (tile, mat) = response(zone, chip.net, im)
            values = contrast(tile, zone.channels)
            masks = {"original": old}
            # response reflects the local x axis for opposite-facing ends.
            side = int(np.linalg.det(mat[:, :2]) < 0)
            control = EndCompletion(model.net, averages[side], model.samples)
            by_side = control.project(values, mat, old.shape, average=True)
            masks["by_side"] = old if by_side is None else by_side
            for label, avg in (("mean_shape", True), ("learned", False)):
                mask = model.project(values, mat, old.shape, average=avg)
                masks[label] = old if mask is None else mask
            gt = (
                np.zeros_like(old)
                if group == "good"
                else load_mask(root, group, path, old.shape)
            )
            counts[group + "/" + path.stem] = {
                label: [int((mask & gt).sum()), int(mask.sum()), int(gt.sum())]
                for label, mask in masks.items()
            }
    return {
        "training_ends": model.samples,
        "validation": held,
        "images": images,
        "counts": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(check(args.root, args.seed), allow_nan=False))
